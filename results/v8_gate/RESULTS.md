# v8: answer-confidence fallback gate (C″), designed on v5 50, evaluated once on v7 30

Local CPU Qwen2.5-1.5B-Instruct Q4_K_M, temperature 0, seed 0. Cost $0. **No new Meko calls** (evidence read from
v5 / v7 logs). Only the local C answerer call was re-run, with `logprobs=True`; the re-run reproduced the
logged C answer on 50/50 design and 30/30 holdout questions (same tokens), so C's accuracy is unchanged.

## Signal and rule (frozen before the holdout run, commit d1f71f2, file `GATE_FROZEN`)

- `ans_minp` = min over the answer-value tokens of C's JSON output (`"answer": "…"`) of exp(token logprob).
  Missing answer span → 0.
- **C″: answer from C; fall back to D (1-call full context) iff `ans_minp < 0.6`.** One signal, one threshold.
- Search space declared up front in `design.py`: R1 = `ans_minp < τ`, R2 = R1 OR `empty_answer`;
  τ ∈ {0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95} (16 combinations). Selection: max design F1, then fewer tokens,
  then the simpler rule. R1 and R2 were identical on the 50 (empty_answer never fired), so R1 was kept. τ = 0.6 and 0.7 tied; the lower τ was kept.
- Not used: `match_quality` / `token_savings` (only v7 context_search has them, v5 does not, so they cannot be designed
  on the v5 set), word overlap and question type (these are already in the v4 signals).

## Design set: v5, n = 50 (in-sample)

| Arm | EM | F1 | tokens/q | fallback |
|---|---:|---:|---:|---:|
| D: full context | 56.0 | 62.5 | 1746 | — |
| C: Meko evidence | 52.0 | 62.1 | 668 | — |
| C′: v4 signals | 54.0 | 64.4 | 1290 | 40% |
| **C″: ans_minp < 0.6** | **58.0** | **66.2** | **1268** | **36%** |
| C″ leave-one-out (select on 49, apply to 1) | 54.0 | 62.2 | 1200 | 32% |

AUC of `ans_minp` for C good (F1 ≥ 0.5) vs bad: 0.76 (v4 "no signal fired": 0.62). The LOO F1 (62.2) matches D and C,
so the in-sample +3.7 over D is mostly threshold fit: the 0.5 → 0.6 step turns on a few questions.

## Holdout: v7, n = 30 (one evaluation; C from the logprob re-run, D from v6, C′ from v7)

| Arm | EM | F1 | tokens/q | saving vs D | fallback |
|---|---:|---:|---:|---:|---:|
| D: full context (v6) | 33.3 | 45.2 | 1803 | — | — |
| C: context_search evidence | 26.7 | 37.5 | 631 | 65.0% | — |
| C′ (v7, v4 signals) | 26.7 | 41.4 | 1544 | 14.4% | 50% (15/30) |
| **C″ (v8 gate)** | **30.0** | **41.9** | **1534** | **14.9%** | **50% (15/30)** |

Paired bootstrap of F1 (10k, seed 0):
- **C″ − D: −3.3 [−10.0, 0.0]** (0 wins / 1 loss / 29 ties)
- **C″ − C′(v7): +0.5 [−8.6, +10.0]** (1 / 1 / 28)

- `ans_minp` still ranks C's answers on new questions (AUC 0.69). Kept questions had C F1 52.2 vs 22.9 on fallback
  questions; the v4 signals had 37.3 vs 37.8.
- The gate did not help the end result, though. Fallback questions are hard for D too (D F1 31.6 there vs 58.9
  on kept ones), so most fallbacks are ties. C and D differ on only 7 of the 30 questions. D was better on 5:
  the gate caught 4 and missed 1 (ans_minp 0.83). C was better on 2: the gate sent both to D and lost them.
  An oracle pick of C or D would reach F1 51.4.

## Conclusion

The token-logprob signal sorts C's good answers from its bad ones better than the v4 heuristics (AUC 0.76 / 0.69
vs 0.62 in-sample). On the holdout, C″ matches C′ at slightly fewer tokens (EM +3.3, F1 +0.5, both within noise)
and is still below full-context D (F1 −3.3, CI [−10, 0]) at a 15% token saving. The fallback decision should be
"will D be better than C?", but low C confidence mostly flags questions that both arms get wrong. At n = 30 with 7
differing questions, no gate can show a significant gain. Honest claim: **~15% fewer tokens than D at a small,
non-significant accuracy cost. No accuracy gain was replicated.**

Files: `run_lp.py` (logprob re-run, design|holdout), `lp_design.jsonl`, `lp_holdout.jsonl`, `design.py` → `design.json`,
`GATE_FROZEN`, `holdout_eval.py` → `holdout.json` / `holdout.out`, logs `run_design.log`, `run_holdout.log`.
Process note: the holdout re-run was started a few seconds before the freeze commit went through (the first `git commit` failed
because no identity was set). It was committed before any holdout output was read. The rule file was not edited after that.
