"""HotpotQA-style EM / token F1 / supporting-fact EM+F1 (official metric shape).

Synthetic-fixture safe: does not download data. Matches the usual HotpotQA
normalization (lowercase, strip punctuation/articles, whitespace collapse).
"""
from __future__ import annotations

import re
import string
from collections import Counter
from typing import Iterable


def normalize_answer(s: str) -> str:
    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        return "".join(ch for ch in text if ch not in set(string.punctuation))

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def exact_match_score(prediction: str, ground_truth: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def f1_score(prediction: str, ground_truth: str) -> float:
    pred_toks = normalize_answer(prediction).split()
    gold_toks = normalize_answer(ground_truth).split()
    if not pred_toks and not gold_toks:
        return 1.0
    if not pred_toks or not gold_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_toks)
    recall = num_same / len(gold_toks)
    return 2 * precision * recall / (precision + recall)


def _fact_set(facts: Iterable) -> set[tuple[str, int]]:
    out = set()
    for item in facts or []:
        if not item:
            continue
        title, sent_id = item[0], int(item[1])
        out.add((title, sent_id))
    return out


def supporting_metrics(prediction_facts, gold_facts) -> tuple[float, float]:
    pred = _fact_set(prediction_facts)
    gold = _fact_set(gold_facts)
    if not pred and not gold:
        return 1.0, 1.0
    em = float(pred == gold)
    if not pred or not gold:
        return em, 0.0
    tp = len(pred & gold)
    precision = tp / len(pred)
    recall = tp / len(gold)
    if precision + recall == 0:
        return em, 0.0
    return em, 2 * precision * recall / (precision + recall)


def evaluate(golds: list[dict], preds: dict[str, dict]) -> dict:
    """preds[qid] = {'answer': str, 'sp': [[title, sent_id], ...]}"""
    n = 0
    em = f1 = sp_em = sp_f1 = 0.0
    missing = []
    for ex in golds:
        qid = ex["_id"]
        pred = preds.get(qid)
        if pred is None:
            missing.append(qid)
            continue
        n += 1
        em += exact_match_score(str(pred.get("answer", "")), str(ex.get("answer", "")))
        f1 += f1_score(str(pred.get("answer", "")), str(ex.get("answer", "")))
        e, f = supporting_metrics(pred.get("sp") or [], ex.get("supporting_facts") or [])
        sp_em += e
        sp_f1 += f
    if n == 0:
        return {"n": 0, "em": 0.0, "f1": 0.0, "sp_em": 0.0, "sp_f1": 0.0, "missing": missing}
    return {
        "n": n,
        "em": em / n,
        "f1": f1 / n,
        "sp_em": sp_em / n,
        "sp_f1": sp_f1 / n,
        "missing": missing,
    }
