"""Parse the Answerer output into a HotpotQA prediction."""
from __future__ import annotations

import json
import re


def _extract_json(text: str) -> dict | None:
    if not text:
        return None
    # fenced block
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    raw = m.group(1) if m else None
    if raw is None:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            raw = text[start : end + 1]
    if not raw:
        return None
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        # try to fix trailing commas
        cleaned = re.sub(r",\s*([}\]])", r"\1", raw)
        try:
            obj = json.loads(cleaned)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            return None
    return None


def _norm_sp(items) -> list[list]:
    out = []
    for item in items or []:
        title, sid = None, None
        if isinstance(item, dict):
            title = item.get("title") or item.get("name")
            sid = item.get("sent_id") if "sent_id" in item else item.get("sentence_index", item.get("index"))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            title, sid = item[0], item[1]
        if title is None or sid is None:
            continue
        try:
            sid = int(sid)
        except (TypeError, ValueError):
            continue
        out.append([str(title), sid])
    return out


_ANSWER_FIELD = re.compile(r'"(?:final_)?answer"\s*:\s*"((?:[^"\\]|\\.)*)"')
_ANSWER_LINE = re.compile(r"(?i)(?:final\s+)?answer\s*[:\-]\s*(.+)")
_SP_PAIR = re.compile(r"\(?\s*[\"']?([^\"'\n,;]+?)[\"']?\s*,\s*(\d+)\s*\)?")


def parse_answer(text: str, example: dict | None = None) -> dict:
    obj = _extract_json(text)
    answer = ""
    sp: list[list] = []
    if obj:
        answer = str(obj.get("answer") or obj.get("final_answer") or "")
        sp = _norm_sp(obj.get("sp") or obj.get("supporting_facts") or obj.get("supporting") or [])
    if not answer:
        # v3: malformed / truncated JSON (bad sp list) still carries a clean answer field
        m = _ANSWER_FIELD.search(text or "")
        if m:
            answer = m.group(1).strip()
    if not answer:
        for line in (text or "").splitlines():
            m = _ANSWER_LINE.search(line)
            if m:
                answer = m.group(1).strip().strip("`").strip('"').strip("'")
                if answer.lower().startswith("{") is False:
                    break
    if not answer:
        # last non-empty short line as a weak fallback
        lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
        if lines:
            answer = lines[-1][:200]
    if not sp:
        for m in _SP_PAIR.finditer(text or ""):
            sp.append([m.group(1).strip(), int(m.group(2))])
    # drop obviously bad titles if we know the context; allow case-insensitive repair
    if example and sp:
        titles = {t for t, _ in (example.get("context") or [])}
        lower = {t.lower(): t for t in titles}

        def repair(title: str) -> str | None:
            if title in titles:
                return title
            if title.lower() in lower:
                return lower[title.lower()]
            # unique prefix / containment
            hits = [t for t in titles if title.lower() in t.lower() or t.lower() in title.lower()]
            if len(hits) == 1:
                return hits[0]
            return None

        repaired = []
        for title, sid in sp:
            rt = repair(str(title))
            if rt is not None:
                repaired.append([rt, sid])
        if repaired:
            sp = repaired
    return {"answer": answer, "sp": sp}
