"""Arm B' (adaptive fallback): run Meko Arm B first; escalate to full context only
when cheap, label-free signals say the compressed answer is likely wrong.

Signals (all computed at test time from the question, the Meko evidence and B's answer;
no gold labels):
  thin_evidence   researcher saw fewer than THIN_SENTS numbered sentences from Meko
  two_entity_q    yes/no or comparison-style question (needs both entities' facts)
  ans_not_in_ev   non-yes/no answer string is not found in the Meko evidence
  empty_answer    answer empty / "unknown" / "insufficient" / "not mentioned"
  ans_in_question answer just copies a span of the question

Fallback modes:
  full   rerun the full-context Arm A pipeline (planner+researcher+answerer)
  reuse  one answerer call over the full paragraphs, reusing B's planner/researcher notes
  direct one answerer call over the full paragraphs + question (default; probe on v3 seed0
         showed it matched/beat 3-agent A at ~1/3 of A's tokens)
"""
from __future__ import annotations

import os
import re
import time

from answer_parse import parse_answer
from arm_a import run_arm_a
from arm_b import run_arm_b
from hotpot_eval import normalize_answer
from hotpot_loader import paragraphs_text
from prompts import ANSWERER_SYS

THIN_SENTS = int(os.environ.get("BP_THIN_SENTS", "5"))
FALLBACK_MODE = os.environ.get("BP_FALLBACK_MODE", "direct")
SIGNALS = [s for s in os.environ.get(
    "BP_SIGNALS", "thin_evidence,two_entity_q,ans_not_in_ev,empty_answer,ans_in_question").split(",") if s]

_YN = re.compile(r"^(is|are|was|were|do|does|did|can|could|has|have|had|will|would)\b", re.I)
_CMP = re.compile(
    r"(,\s*[^,?]+\s+or\s+[^,?]+\?$)|\bboth\b|\bin common\b|\bshare\b|\bsame\b|\bdifference\b|"
    r"\b(born|founded|released|formed) first\b|\bfarther\b|\b(older|younger|earlier|later)\b",
    re.I,
)
_EMPTY = re.compile(r"\b(unknown|insufficient|not (mentioned|provided|specified|stated)|cannot be determined|no information|n/?a)\b", re.I)


def compute_signals(question: str, answer: str, evidence: str, sent_n: int) -> dict:
    q = (question or "").strip()
    an = normalize_answer(answer or "")
    evn = normalize_answer(evidence or "")
    yn = bool(_YN.match(q))
    return {
        "thin_evidence": int(sent_n) < THIN_SENTS,
        "two_entity_q": yn or bool(_CMP.search(q)),
        "ans_not_in_ev": (not yn) and an not in ("yes", "no") and (an == "" or an not in evn),
        "empty_answer": an == "" or bool(_EMPTY.search(answer or "")),
        "ans_in_question": an != "" and an not in ("yes", "no") and an in normalize_answer(q),
        "sent_n": int(sent_n),
    }


def _fallback_reuse(example: dict, llm, brow: dict, direct: bool = False) -> dict:
    paras = paragraphs_text(example)
    t = brow.get("texts") or {}
    if direct:
        user = (f"Paragraphs:\n{paras}\n\nQuestion: {example['question']}\n\n"
                "Return JSON with the final answer and supporting facts.")
    else:
        user = (
            f"Paragraphs:\n{paras}\n\nQuestion: {example['question']}\n\n"
            f"Planner output:\n{t.get('planner', '')}\n\n"
            f"Researcher output (from a partial retrieval; may be incomplete):\n{t.get('researcher', '')}\n\n"
            "Return JSON with the final answer and supporting facts."
        )
    a = llm.chat([{"role": "system", "content": ANSWERER_SYS}, {"role": "user", "content": user}], max_tokens=256)
    return {
        "pred": parse_answer(a["text"], example),
        "usages": [{"agent": "answerer_fallback", **{k: a[k] for k in ("input_tokens", "output_tokens", "total_tokens", "latency_s", "model")}}],
        "text": a["text"],
    }


def run_arm_bprime(example: dict, llm, meko, datapack_id: str) -> dict:
    t0 = time.time()
    b = run_arm_b(example, llm, meko, datapack_id)
    t = b.get("texts") or {}
    sig = compute_signals(example["question"], (b.get("pred") or {}).get("answer", ""),
                          t.get("retrieved_researcher", ""), t.get("researcher_sent_n", 0) or 0)
    fired = [s for s in SIGNALS if sig.get(s)]
    row = dict(b)
    row["arm"] = "Bprime"
    row["b_pred"] = b.get("pred")
    row["b_total_tokens"] = b.get("total_tokens", 0)
    row["signals"] = sig
    row["signals_fired"] = fired
    row["fallback"] = bool(fired)
    row["fallback_mode"] = FALLBACK_MODE if fired else None
    usages = list(b.get("usages") or [])
    if fired:
        if FALLBACK_MODE == "full":
            fa = run_arm_a(example, llm)
            fb = {"pred": fa["pred"], "usages": [{**u, "agent": "fallback_" + u["agent"]} for u in fa["usages"]], "text": fa["texts"].get("answerer", "")}
        else:
            fb = _fallback_reuse(example, llm, b, direct=(FALLBACK_MODE == "direct"))
        usages += fb["usages"]
        row["pred"] = fb["pred"]
        row.setdefault("texts", {})["fallback_answerer"] = fb["text"]
        conv = b.get("conversation_id")
        fu = fb["usages"]
        try:  # best effort: log the escalation in Meko's token ledger too
            meko.track_token_usage(datapack_id, conv, "answerer_fallback",
                                   sum(u["input_tokens"] for u in fu), sum(u["output_tokens"] for u in fu), fu[0]["model"])
        except Exception as e:  # noqa: BLE001
            row.setdefault("meko_errors", []).append(f"track_fallback {type(e).__name__}: {e}")
    row["usages"] = usages
    row["input_tokens"] = sum(u["input_tokens"] for u in usages)
    row["output_tokens"] = sum(u["output_tokens"] for u in usages)
    row["total_tokens"] = sum(u["total_tokens"] for u in usages)
    row["wall_s"] = time.time() - t0
    return row
