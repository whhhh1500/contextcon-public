"""Baseline A: every agent sees all 10 paragraphs plus the full upstream handoff."""
from __future__ import annotations

import time

from answer_parse import parse_answer
from hotpot_loader import paragraphs_text
from prompts import ANSWERER_SYS, PLANNER_SYS, RESEARCHER_SYS


def run_arm_a(example: dict, llm) -> dict:
    paras = paragraphs_text(example)
    question = example["question"]
    t0 = time.time()
    usages = []
    texts = {}

    planner_user = (
        f"Paragraphs:\n{paras}\n\nQuestion: {question}\n\nList the sub-questions."
    )
    p = llm.chat(
        [{"role": "system", "content": PLANNER_SYS}, {"role": "user", "content": planner_user}],
        max_tokens=256,
    )
    usages.append({"agent": "planner", **{k: p[k] for k in ("input_tokens", "output_tokens", "total_tokens", "latency_s", "model")}})
    texts["planner"] = p["text"]

    researcher_user = (
        f"Paragraphs:\n{paras}\n\nQuestion: {question}\n\n"
        f"Planner output:\n{p['text']}\n\nExtract evidence for each sub-question."
    )
    r = llm.chat(
        [{"role": "system", "content": RESEARCHER_SYS}, {"role": "user", "content": researcher_user}],
        max_tokens=512,
    )
    usages.append({"agent": "researcher", **{k: r[k] for k in ("input_tokens", "output_tokens", "total_tokens", "latency_s", "model")}})
    texts["researcher"] = r["text"]

    answerer_user = (
        f"Paragraphs:\n{paras}\n\nQuestion: {question}\n\n"
        f"Planner output:\n{p['text']}\n\n"
        f"Researcher output:\n{r['text']}\n\n"
        "Return JSON with the final answer and supporting facts."
    )
    a = llm.chat(
        [{"role": "system", "content": ANSWERER_SYS}, {"role": "user", "content": answerer_user}],
        max_tokens=256,
    )
    usages.append({"agent": "answerer", **{k: a[k] for k in ("input_tokens", "output_tokens", "total_tokens", "latency_s", "model")}})
    texts["answerer"] = a["text"]

    pred = parse_answer(a["text"], example)
    return {
        "id": example["_id"],
        "arm": "A",
        "question": question,
        "gold_answer": example.get("answer"),
        "pred": pred,
        "usages": usages,
        "texts": texts,
        "wall_s": time.time() - t0,
        "input_tokens": sum(u["input_tokens"] for u in usages),
        "output_tokens": sum(u["output_tokens"] for u in usages),
        "total_tokens": sum(u["total_tokens"] for u in usages),
    }
