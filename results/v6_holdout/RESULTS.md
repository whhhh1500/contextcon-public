# v6: held-out check of v5 C' on 30 new HotpotQA questions — **did not replicate**

Setup (fixed before running; nothing was tuned on these questions):

- 30 new questions from `data/hotpot_dev_distractor.parquet` (HF distractor validation), excluding
  the 50 ids in `data/hotpot_sample50.json`; `random.Random(20261129).sample(pool, 30)` →
  `holdout_sample.json`. No overlap with the v1–v5 questions (asserted in code).
- Their paragraphs were uploaded to a new Meko datapack `ctxcon-hotpot-holdout-v6`
  (one markdown file, 177,905 bytes, indexing `completed`); id in `kb_manifest.json`.
- C' rule unchanged from v4/v5: `arm_bprime.compute_signals`, THIN_SENTS=5, all five signals.
- Local CPU Qwen2.5-1.5B-Instruct Q4_K_M, temperature 0, 4 threads. Cost $0, no paid API.
- Run 2026-11-29 02:23–02:50 UTC+8 (C/D for 30 questions: 820 s; A partial).

## ⚠ Retrieval was not the same as v4/v5: Meko free-tier limit

Every `knowledgebase_search` call in this run came back as an in-band error
(`free_tier_limit_reached: Limit of 1000 lifetime requests for 'knowledgebase_search'`,
counter 1119→1123+). The client treats that as a normal result, so the run kept going.
The C evidence therefore came only from the single `context_search` on the question; the bridge-hop
and sub-question searches returned nothing. Median numbered evidence was 4 sentences
(v5: 10), 5/30 questions had none. **This holdout tests C' with degraded Meko retrieval, not the
v5 pipeline.** (v3/v4 logs also contain this error once per seed, on question
5ac51a05…, so the cap was already being hit occasionally back then.)

## Results (n = 30)

| Arm | EM | F1 | tokens/q (answer calls) | tokens/q incl. planner | fallback |
|---|---:|---:|---:|---:|---:|
| D: 1 call, full context (no Meko) | 33.3 | 45.2 | 1803 | 1803 | — |
| C: 1 call, Meko evidence only | 16.7 | 21.7 | 506 | 854 | — |
| **C': C + v4 signals → D** | **30.0** | **41.9** | **1926** | **2273** | **76.7% (23/30)** |

- "answer calls" counts tokens the same way v5 did (C answerer + D on fallback). v5's C/C' token figures
  left out the planner call that produces the sub-question queries; the last column adds it back
  (348 tokens/q here).
- Paired bootstrap of F1 (10k, seed 0): **C'−D −3.3 [−10.0, 0.0]** (0 wins / 1 loss / 29 ties);
  C−D −23.5 [−41.8, −5.1] (2 / 11 / 17).
- Fired signals: thin_evidence 16, ans_not_in_ev 8, ans_in_question 8, two_entity_q 8.
  On the 23 fallback questions C F1 was 25.5 vs D 51.8, so the signals caught the bad cases. On the 7 kept
  questions C F1 was 9.5 vs D 23.8, so one miss cost C' 3.3 F1.
- Partial A (3-agent full context, `run_arm_a` unchanged), first 11 questions only (time cap):
  A EM 9.1 / F1 30.3 / 4745 tokens/q; on the same 11, C' and D are both EM 9.1 / F1 20.3.
  C'−A −10.0 [−24.5, 0.0] (0 / 2 / 9), n=11.

## Conclusion

On new questions the v5 claim (C' ≥ A/D on accuracy with ~26% fewer tokens than D) **did not hold**:
C' was slightly worse than D on F1 and, with a 77% fallback rate, used **more** tokens than D (1926 vs 1803,
+6.8%; +26% counting the planner). The fallback rule itself worked as a safety net: it sent most of the
bad Meko answers to full context. The cause is Meko retrieval being capped. Until
`knowledgebase_search` works again (paid Meko tier or a new limit), C' cannot save tokens, and the v5
numbers should be presented as in-sample (50 questions) only.
A fair rerun of this holdout needs working `knowledgebase_search`. Re-run with the same seed
and the same scripts; the datapack is already uploaded, so pass the existing `kb_manifest.json`.

Files: `run_holdout.py` (sample + upload + retrieval + C/D), `holdout.jsonl`, `run_a.py`, `arm_a.jsonl`
(11 rows), `analyze.py` → `summary.json`, `analyze.out`, logs `run.log`, `run_a.log`.
