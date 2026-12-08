"""Baseline A: every agent sees all 10 paragraphs plus the full upstream handoff.

No LLM is called here. `build_transcript` only assembles the prompts so a later
runner can plug in a generate() function (Meko Workbench or a local model).
"""
from __future__ import annotations

from hotpot_loader import paragraphs_text


PLANNER_SYS = (
    "You are Planner. Break the multi-hop question into ordered sub-questions. "
    "Do not invent facts that are not supported by the paragraphs."
)
RESEARCHER_SYS = (
    "You are Researcher. For each sub-question, quote supporting sentences "
    "from the paragraphs and name the title of the paragraph they come from."
)
ANSWERER_SYS = (
    "You are Answerer. Give a short answer and list supporting facts as "
    "(title, sentence_index) pairs. Sentence index is 0-based inside that paragraph."
)


def build_transcript(example: dict, planner_out: str = "", researcher_out: str = "") -> dict:
    paras = paragraphs_text(example)
    question = example["question"]
    planner_user = f"Paragraphs:\n{paras}\n\nQuestion: {question}\n\nList the sub-questions."
    researcher_user = (
        f"Paragraphs:\n{paras}\n\nQuestion: {question}\n\n"
        f"Planner output:\n{planner_out or '[pending]'}\n\n"
        "Extract evidence for each sub-question."
    )
    answerer_user = (
        f"Paragraphs:\n{paras}\n\nQuestion: {question}\n\n"
        f"Planner output:\n{planner_out or '[pending]'}\n\n"
        f"Researcher output:\n{researcher_out or '[pending]'}\n\n"
        "Final answer and supporting facts."
    )
    return {
        "_id": example["_id"],
        "question": question,
        "gold_answer": example.get("answer"),
        "turns": [
            {"agent": "planner", "system": PLANNER_SYS, "user": planner_user},
            {"agent": "researcher", "system": RESEARCHER_SYS, "user": researcher_user},
            {"agent": "answerer", "system": ANSWERER_SYS, "user": answerer_user},
        ],
    }


def char_counts(transcript: dict) -> dict:
    rows = []
    total = 0
    for turn in transcript["turns"]:
        n = len(turn["system"]) + len(turn["user"])
        rows.append({"agent": turn["agent"], "input_chars": n})
        total += n
    return {"per_agent": rows, "input_chars_total": total}
