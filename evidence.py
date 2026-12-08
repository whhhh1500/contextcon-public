"""Map Meko retrieval hits back onto numbered HotpotQA sentences.

The answerer only sees sentences that appeared in a Meko hit, never the
full 10-paragraph context. Indices are the official 0-based ones.
"""
from __future__ import annotations

import json
import re
from typing import Any


def _fold(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def example_sentences(example: dict) -> list[tuple[str, int, str]]:
    out = []
    for title, sents in example.get("context") or []:
        for i, sent in enumerate(sents):
            out.append((str(title), int(i), str(sent)))
    return out


def _iter_chunk_texts(obj: Any) -> list[str]:
    texts: list[str] = []

    def walk(x: Any) -> None:
        if isinstance(x, dict):
            t = (
                x.get("chunk_text")
                or x.get("text")
                or x.get("content")
                or x.get("chunk")
                or x.get("memory")
                or x.get("snippet")
                or x.get("body")
            )
            if isinstance(t, str) and t.strip():
                texts.append(t)
            for k in ("results", "memory", "knowledge_base", "conversation", "items", "hits", "data"):
                if k in x:
                    walk(x[k])
        elif isinstance(x, list):
            for it in x:
                walk(it)
        elif isinstance(x, str) and x.strip() and x != "[no results]":
            texts.append(x)

    walk(obj)
    return texts


def hits_to_sentences(result: Any, example: dict, min_fold: int = 16) -> list[tuple[str, int, str]]:
    """Return unique (title, sent_id, sentence) covered by retrieval hits."""
    chunks = _iter_chunk_texts(result)
    if not chunks:
        return []
    folded_chunks = [_fold(c) for c in chunks]
    ranked: list[tuple[int, int, tuple[str, int, str]]] = []
    seen: set[tuple[str, int]] = set()
    for order, (title, idx, sent) in enumerate(example_sentences(example)):
        fs = _fold(sent)
        rank = None
        for ci, fc in enumerate(folded_chunks):
            if len(fs) < min_fold:
                # short sentences: require exact folded containment with a tighter check
                ok = bool(fs) and fs in fc and len(fs) >= 8
            else:
                ok = fs in fc or (len(fc) >= min_fold and fc in fs)
            if ok:
                rank = ci
                break
        if rank is not None and (title, idx) not in seen:
            seen.add((title, idx))
            ranked.append((rank, order, (title, idx, sent)))
    # v3: keep Meko's retrieval rank (best chunk first) instead of context order,
    # so the title budget keeps the top-ranked paragraphs.
    ranked.sort(key=lambda x: (x[0], x[1]))
    return [r[2] for r in ranked]


def merge_sentence_lists(*lists: list[tuple[str, int, str]]) -> list[tuple[str, int, str]]:
    seen: set[tuple[str, int]] = set()
    out = []
    for lst in lists:
        for title, idx, sent in lst:
            key = (title, idx)
            if key in seen:
                continue
            seen.add(key)
            out.append((title, idx, sent))
    return out


def format_numbered_evidence(sents: list[tuple[str, int, str]], max_sents: int = 14) -> str:
    if not sents:
        return "[no numbered sentences recovered from retrieval]"
    chosen = sents[:max_sents]
    lines = [
        "Retrieved supporting sentences. Copy titles EXACTLY and use the 0-based indices shown:",
        "",
    ]
    current = None
    for title, idx, sent in chosen:
        if title != current:
            lines.append(f"[{title}]")
            current = title
        lines.append(f"{idx}. {sent}")
    return "\n".join(lines)


def evidence_memory_text(qid: str, question: str, sents: list[tuple[str, int, str]], planner: str = "", researcher: str = "") -> str:
    body = format_numbered_evidence(sents, max_sents=14)
    parts = [f"QID {qid}. Question: {question}", body]
    if planner:
        parts.append("Planner:\n" + planner[:800])
    if researcher:
        parts.append("Researcher:\n" + researcher[:1200])
    return "\n\n".join(parts)


def expand_to_full_titles(sents: list[tuple[str, int, str]], example: dict) -> list[tuple[str, int, str]]:
    """If any sentence from a title was retrieved, include every sentence of that title."""
    titles = []
    seen = set()
    for title, _, _ in sents:
        if title not in seen:
            seen.add(title)
            titles.append(title)
    by_title: dict[str, list[tuple[str, int, str]]] = {t: [] for t in titles}
    for title, idx, sent in example_sentences(example):
        if title in by_title:
            by_title[title].append((title, idx, sent))
    out: list[tuple[str, int, str]] = []
    for title in titles:
        out.extend(by_title[title])
    return out


def select_evidence(
    sents: list[tuple[str, int, str]],
    example: dict,
    max_titles: int = 5,
    max_sents: int = 24,
) -> list[tuple[str, int, str]]:
    """Expand retrieved titles to full numbered paragraphs, then cap by title budget."""
    expanded = expand_to_full_titles(sents, example)
    if not expanded:
        return sents[:max_sents]
    titles: list[str] = []
    for title, _, _ in expanded:
        if title not in titles:
            titles.append(title)
    chosen: list[tuple[str, int, str]] = []
    used = 0
    for title in titles:
        block = [s for s in expanded if s[0] == title]
        if used >= max_titles:
            break
        if chosen and len(chosen) + len(block) > max_sents:
            break
        chosen.extend(block)
        used += 1
    return chosen or expanded[:max_sents]


def _title_key(title: str) -> str:
    return _fold(re.sub(r"\s*\(.*?\)", "", title or ""))


def mentioned_titles(sents: list[tuple[str, int, str]], kb_titles: list[str], question: str = "", limit: int = 3) -> list[str]:
    """v3 bridge hop: KB document titles named inside retrieved sentences / the question
    whose paragraph was not retrieved yet (the second hop of a multi-hop question)."""
    have = {t for t, _, _ in sents}
    text = _fold(" ".join(s for _, _, s in sents) + " " + (question or ""))
    cands = []
    for t in kb_titles:
        k = _title_key(t)
        if t in have or len(k) < 4 or k not in text:
            continue
        cands.append(t)
    # prefer specific (longer) names; drop names that are substrings of a longer candidate
    cands.sort(key=lambda t: -len(_title_key(t)))
    out: list[str] = []
    for t in cands:
        k = _title_key(t)
        if any(k != _title_key(o) and k in _title_key(o) for o in out):
            continue
        if any(_title_key(o) == k for o in out):
            continue
        out.append(t)
        if len(out) >= limit:
            break
    return out


def select_evidence_ranked(
    first: list[tuple[str, int, str]],
    hop: list[tuple[str, int, str]],
    rest: list[tuple[str, int, str]],
    example: dict,
    max_titles: int = 5,
    max_sents: int = 24,
    lead_titles: int = 2,
) -> list[tuple[str, int, str]]:
    """v3: title order = top first-stage hits, then bridge-hop titles, then the rest.
    Each title is expanded to its full paragraph; a block that would overflow is truncated
    (keep its first sentences) instead of dropping the whole paragraph."""
    order: list[str] = []
    def add(lst, cap=None):
        n = 0
        for t, _, _ in lst:
            if t not in order:
                if cap is not None and n >= cap:
                    break
                order.append(t)
                n += 1
    add(first, lead_titles)
    add(hop)
    add(first)
    add(rest)
    order = order[:max_titles]
    by_title: dict[str, list[tuple[str, int, str]]] = {t: [] for t in order}
    for t, i, s in example_sentences(example):
        if t in by_title:
            by_title[t].append((t, i, s))
    chosen: list[tuple[str, int, str]] = []
    for t in order:
        room = max_sents - len(chosen)
        if room <= 0:
            break
        chosen.extend(by_title[t][: max(room, 0)])
    return chosen
