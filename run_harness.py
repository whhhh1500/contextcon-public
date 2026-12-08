#!/usr/bin/env python3
"""Dry-run the ContextCon HotpotQA harness on the local synthetic fixture.

Does not call Meko or any LLM. Gold-as-prediction checks that EM/F1 = 1.0.
"""
from __future__ import annotations

import json
from pathlib import Path

from baseline_a import build_transcript, char_counts
from hotpot_eval import evaluate
from hotpot_loader import load_hotpot, sample_examples

ROOT = Path(__file__).resolve().parent


def main() -> None:
    data = load_hotpot()
    batch = sample_examples(data, n=50, seed=0)
    transcripts = []
    gold_preds = {}
    for ex in batch:
        tr = build_transcript(ex)
        transcripts.append({"id": ex["_id"], "chars": char_counts(tr)})
        gold_preds[ex["_id"]] = {"answer": ex["answer"], "sp": ex.get("supporting_facts") or []}
    metrics = evaluate(batch, gold_preds)
    empty = evaluate(batch, {ex["_id"]: {"answer": "", "sp": []} for ex in batch})
    out = {
        "note": "synthetic fixture only; not a contest score; no LLM or Meko run",
        "n_loaded": len(data),
        "n_sampled": len(batch),
        "gold_self_check": metrics,
        "empty_pred": empty,
        "baseline_a_char_counts": transcripts,
    }
    dest = ROOT / "harness_dryrun.json"
    dest.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
