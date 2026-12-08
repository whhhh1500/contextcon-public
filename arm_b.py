"""Meko B: paragraphs go to the knowledge base; agents see retrieved numbered sentences."""
from __future__ import annotations

import time

from answer_parse import parse_answer
from evidence import (
    evidence_memory_text,
    format_numbered_evidence,
    hits_to_sentences,
    mentioned_titles,
    merge_sentence_lists,
    select_evidence_ranked,
)
from meko_client import MekoClient, format_search_hits
from prompts import ANSWERER_SYS_B as ANSWERER_SYS, PLANNER_SYS, RESEARCHER_SYS


def _safe_search(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def _safe_trace(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def run_arm_b(example: dict, llm, meko: MekoClient, datapack_id: str) -> dict:
    question = example["question"]
    qid = example["_id"]
    t0 = time.time()
    usages = []
    texts = {}
    meko_calls = []
    meko_errors = []

    conv, err = _safe_trace(meko.conversation_create, datapack_id, f"hotpot {qid}", "planner")
    meko_calls.append({"tool": "conversation_create", "ok": err is None, "error": err})
    if err:
        meko_errors.append(err)
        conv = f"local-{qid}"

    hits, err = _safe_search(meko.knowledgebase_search, datapack_id, question, conv, "planner", 10)
    meko_calls.append({"tool": "knowledgebase_search", "ok": err is None, "error": err})
    extra = []
    if err:
        meko_errors.append(err)
    ctx, err2 = _safe_search(meko.context_search, datapack_id, question, conv, "planner", 8)
    meko_calls.append({"tool": "context_search", "ok": err2 is None, "error": err2})
    if err2:
        meko_errors.append(err2)
    else:
        extra.append(ctx)
    if hits is None and extra:
        hits = extra[0]
    first_sents = hits_to_sentences(hits, example)
    for extra_hits in extra:
        first_sents = merge_sentence_lists(first_sents, hits_to_sentences(extra_hits, example))

    # v3 bridge hop: query Meko for KB documents named in the first-stage hits.
    kb_titles = [str(t) for t, _ in (example.get("context") or [])]
    hop_titles = mentioned_titles(first_sents, kb_titles, question, limit=3)
    hop_sents: list = []
    for ht in hop_titles:
        hh, err = _safe_search(meko.knowledgebase_search, datapack_id, ht, conv, "planner", 4)
        meko_calls.append({"tool": "knowledgebase_search", "query": ht[:80], "hop": True, "ok": err is None, "error": err})
        if err:
            meko_errors.append(err)
            continue
        hop_sents = merge_sentence_lists(hop_sents, [x for x in hits_to_sentences(hh, example) if x[0] == ht])
    texts["hop_titles"] = hop_titles
    planner_sents = select_evidence_ranked(first_sents, hop_sents, [], example, max_titles=4, max_sents=14)
    retrieved = format_numbered_evidence(planner_sents, max_sents=14)
    if retrieved.startswith("[no numbered"):
        retrieved = format_search_hits(hits)
    texts["retrieved_planner"] = retrieved
    texts["planner_sent_n"] = len(planner_sents)

    planner_user = (
        f"Retrieved context (numbered sentences only, not the full document):\n{retrieved}\n\n"
        f"Question: {question}\n\nList the sub-questions."
    )
    p = llm.chat(
        [{"role": "system", "content": PLANNER_SYS}, {"role": "user", "content": planner_user}],
        max_tokens=256,
    )
    usages.append({"agent": "planner", **{k: p[k] for k in ("input_tokens", "output_tokens", "total_tokens", "latency_s", "model")}})
    texts["planner"] = p["text"]
    _, err = _safe_trace(
        meko.conversation_add_message,
        datapack_id, conv, planner_user, p["text"], "planner",
        "plan sub-questions from retrieved numbered sentences",
    )
    if err:
        meko_errors.append(err)
    _safe_trace(meko.track_token_usage, datapack_id, conv, "planner", p["input_tokens"], p["output_tokens"], p["model"])

    subqs = [ln.strip(" -.0123456789)") for ln in p["text"].splitlines() if ln.strip()]
    subqs = [s for s in subqs if len(s) > 8][:4] or [question]
    sub_sents: list = []
    ev_notes = []
    for sq in subqs:
        hits, err = _safe_search(meko.knowledgebase_search, datapack_id, sq, conv, "researcher", 6)
        meko_calls.append({"tool": "knowledgebase_search", "query": sq[:80], "ok": err is None, "error": err})
        if err:
            meko_errors.append(err)
        sub_sents = merge_sentence_lists(sub_sents, hits_to_sentences(hits, example))
        ev_notes.append(sq)
    research_sents = select_evidence_ranked(first_sents, hop_sents, sub_sents, example, max_titles=5, max_sents=24)
    retrieved_r = format_numbered_evidence(research_sents, max_sents=24)
    if retrieved_r.startswith("[no numbered"):
        retrieved_r = format_search_hits(hits)
    texts["retrieved_researcher"] = retrieved_r
    texts["researcher_sent_n"] = len(research_sents)
    texts["subquestions"] = ev_notes

    researcher_user = (
        f"Retrieved numbered sentences:\n{retrieved_r}\n\nQuestion: {question}\n\n"
        f"Planner output:\n{p['text']}\n\n"
        "For each sub-question, quote the supporting sentences and cite them as "
        '["Paragraph Title", sentence_index] using the numbers shown above.'
    )
    r = llm.chat(
        [{"role": "system", "content": RESEARCHER_SYS}, {"role": "user", "content": researcher_user}],
        max_tokens=512,
    )
    usages.append({"agent": "researcher", **{k: r[k] for k in ("input_tokens", "output_tokens", "total_tokens", "latency_s", "model")}})
    texts["researcher"] = r["text"]
    _safe_trace(
        meko.conversation_add_message,
        datapack_id, conv, researcher_user, r["text"], "researcher",
        "extract evidence from numbered KB hits",
    )
    _safe_trace(meko.track_token_usage, datapack_id, conv, "researcher", r["input_tokens"], r["output_tokens"], r["model"])

    mem_text = evidence_memory_text(qid, question, research_sents, planner=p["text"], researcher=r["text"])
    _, err = _safe_search(meko.memory_add, datapack_id, mem_text[:4000], conv, "researcher")
    meko_calls.append({"tool": "memory_add", "ok": err is None, "error": err})
    if err:
        meko_errors.append(err)

    mem_hits = None
    memory_blob = ""
    for attempt in range(3):
        time.sleep(0.6 if attempt else 0.3)
        mem_hits, err = _safe_search(meko.memory_search, datapack_id, question, conv, "answerer", 8)
        meko_calls.append({"tool": "memory_search", "attempt": attempt, "ok": err is None, "error": err})
        if err:
            meko_errors.append(err)
            break
        blob = format_search_hits(mem_hits)
        if blob and blob != "[no results]" and "no matching" not in blob.lower():
            memory_blob = blob
            break
    texts["retrieved_memory"] = memory_blob

    # Answerer always gets the numbered sentences recovered from Meko hits.
    evidence_pack = format_numbered_evidence(research_sents, max_sents=24)
    answerer_user = (
        f"Numbered evidence retrieved from shared memory / knowledge base:\n{evidence_pack}\n\n"
        f"Question: {question}\n\n"
        f"Planner output:\n{p['text']}\n\n"
        f"Researcher output:\n{r['text']}\n\n"
        "Return JSON with the short answer and supporting facts. "
        "sp titles and indices must come from the numbered evidence above."
    )
    a = llm.chat(
        [{"role": "system", "content": ANSWERER_SYS}, {"role": "user", "content": answerer_user}],
        max_tokens=256,
    )
    usages.append({"agent": "answerer", **{k: a[k] for k in ("input_tokens", "output_tokens", "total_tokens", "latency_s", "model")}})
    texts["answerer"] = a["text"]
    _safe_trace(
        meko.conversation_add_message,
        datapack_id, conv, answerer_user, a["text"], "answerer",
        "answer from numbered retrieved sentences",
    )
    _safe_trace(meko.track_token_usage, datapack_id, conv, "answerer", a["input_tokens"], a["output_tokens"], a["model"])

    pred = parse_answer(a["text"], example)
    return {
        "id": qid,
        "arm": "B",
        "question": question,
        "gold_answer": example.get("answer"),
        "pred": pred,
        "usages": usages,
        "texts": texts,
        "conversation_id": conv,
        "meko_calls": meko_calls,
        "meko_errors": meko_errors,
        "wall_s": time.time() - t0,
        "input_tokens": sum(u["input_tokens"] for u in usages),
        "output_tokens": sum(u["output_tokens"] for u in usages),
        "total_tokens": sum(u["total_tokens"] for u in usages),
    }
