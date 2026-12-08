# v5: 1-call Meko answerer + label-free fallback (C')

Same 50 HotpotQA distractor-dev questions, local CPU Qwen2.5-1.5B-Instruct-Q4_K_M, greedy decoding
(temperature 0, so seeds 0/1/2 give identical outputs, as the zero-width v4 CIs already showed). Cost $0.

Finding that drove v5: the 3-agent pipeline (planner → researcher → answerer) was the expensive part.
A single full-context answerer call (D, no Meko) already beat 3-agent A (F1 62.5 vs 62.1 at 1/3 the tokens),
so the fair question is "Meko evidence vs full context at the same pipeline shape".

| Arm | EM | F1 | tokens/q | saving vs A | saving vs D | fallback |
|---|---:|---:|---:|---:|---:|---:|
| A: 3-agent, full context (no Meko) | 52.0 | 62.1 | 5307 | — | — | — |
| v4 B': 3-agent Meko + fallback | 52.0 | 60.9 | 2702 | 49.1% | −54.8% | 42% |
| D: 1 call, full context (no Meko) | 56.0 | 62.5 | 1746 | 67.1% | — | — |
| C: 1 call, Meko evidence only | 52.0 | 62.1 | 668 | 87.4% | 61.8% | — |
| **C': C + v4 fallback signals → D** | **54.0** | **64.4** | **1290** | **75.7%** | **26.1%** | 40% |

- C reuses the Meko retrieval (numbered evidence) logged in the v4 seed0 run; no new Meko calls.
- C' uses the **unchanged** v4 label-free signals (thin evidence, yes/no or comparison question,
  answer not in evidence, empty answer, answer copied from question), recomputed on C's answer. Not tuned on v5.
- Paired bootstrap (10k) of F1 differences: C'−A +2.3 [−5.3, +10.2] (8 wins / 7 losses);
  C'−D +1.9 [−5.8, +9.7]; C−D −0.3 [−9.9, +9.0]. **Accuracy is statistically tied at n=50; the token saving is the robust result.**
- Rule search over the 31 signal subsets for v4 B' (policy_eval.py) found no honest gain: best-on-50 F1 61.3,
  leave-one-out-selected rule F1 56.3. So we changed the pipeline shape, not the rule.
- Tokens count local LLM prompt+completion only; Meko server-side retrieval is not counted.
- 15 of the 50 D answers were produced on this run with llama-cpp-python 0.3.38 (the venv was rebuilt);
  the other 35 come from v4 (probe / fallback rows).

Files: `arm_c_1call.py`, `fill_direct.py`, `compare_1call.py` (+ `.json/.out`), `paired_boot.py`, `policy_eval.py`.
Reproduce: `.venv/bin/python results/v5/compare_1call.py && .venv/bin/python results/v5/paired_boot.py`.
