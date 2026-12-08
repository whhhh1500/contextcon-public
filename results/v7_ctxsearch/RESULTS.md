# v7: v6 holdout re-run with `context_search` only (Meko `knowledgebase_search` capped)

Same 30 held-out HotpotQA questions as v6 (seed 20261129, datapack `ctxcon-hotpot-holdout-v6`, no re-upload).
Local CPU Qwen2.5-1.5B-Instruct Q4_K_M, temperature 0. Cost $0, no paid API, no new Meko account.
Run 2026-11-29 03:27–03:37 UTC+8.

## What changed

1. **`meko_client` no longer swallows quota errors.** In-band `free_tier_limit_reached` (and any
   tier/limit/quota-shaped error, `isError` quota text, HTTP 402/429 after one retry) now raises
   `MekoQuotaError` and is appended to `meko_quota_errors.log`; it is never retried and never returned as a
   search result. The v7 runner stops on it instead of answering from empty evidence. **None occurred in v7.**
2. **SSE parsing bug fixed.** Meko's `text/event-stream` replies carry no charset, so `requests` decoded them
   as ISO-8859-1 and `str.splitlines()` then split inside JSON strings (UTF-8 bytes like `0x85` became line
   breaks). That is the "MCP SSE JSON truncated" error seen once in v6 and once here (question 15).
   Now the body is decoded as UTF-8 and split on `\n` only.
3. **Retrieval = `context_search(force_source="knowledge_base")` only, ≤ 3 calls/question, no LLM planner:**
   call 1 = question text; calls 2–3 = v4 bridge-hop titles (`evidence.mentioned_titles`), then named
   entities from the question (quoted / capitalised spans), skipping titles already retrieved.
   Evidence assembly (`select_evidence_ranked`, 5 titles / 24 sentences), answerer prompt and the C′
   fallback rule (`arm_bprime.compute_signals`, THIN_SENTS = 5, all five signals) are **unchanged**.
   D (full-context, 1 call) is reused from v6 `holdout.jsonl`.

## Meko usage

- `context_search` still works on the free tier. Responses carry no quota or remaining-count field
  (only `token_savings`, `match_quality`, `agent_hint`), and there is no REST usage endpoint
  (`/usage`, `/me`, … → 404), so **the remaining allowance is unknown**.
- Calls in the scored run: **74** (1 call: 3 questions, 2 calls: 10, 3 calls: 17; mean 2.47/question).
  Extra calls: probe 2 (one rejected for a non-hex conversation id), a failed attempt on question 15
  (3 retries hit by the SSE bug), and 1 debug replay. **About 80 `context_search` requests in total.**
- KB hits per call: mean 1.66, 15/74 calls returned none (context_search applies an absolute distance
  cutoff and often returns 1 chunk even with limit 8). match_quality: high 8, mid 51, low 15.
- Numbered evidence: median 9 sentences, 1/30 questions empty (v6: median 4, 5/30 empty).

## Results (n = 30)

| Arm | EM | F1 | tokens/q (excl. planner) | tokens/q (incl. planner) | fallback |
|---|---:|---:|---:|---:|---:|
| D: 1 call, full context (no Meko; v6 rows) | 33.3 | 45.2 | 1803 | 1803 | — |
| C: 1 call, context_search evidence only | 26.7 | 37.5 | 631 | 631 | — |
| **C′: C + v4 signals → D** | **26.7** | **41.4** | **1544** | **1544** | **50.0% (15/30)** |
| v6 C′ (degraded retrieval, for reference) | 30.0 | 41.9 | 1926 | 2273 | 76.7% |

v7 has no planner call, so both token columns are identical (v6's planner cost 348 tokens/q).
Tokens count local LLM prompt+completion only; Meko server-side retrieval is not counted.

Paired bootstrap of F1 (10k, seed 0):

- **C′ − D: −3.8 [−16.7, +5.7]** (1 win / 2 losses / 27 ties)
- **C − D: −7.7 [−22.2, +7.3]** (2 / 5 / 23)
- C(v7) − C(v6): +15.8 [+5.0, +28.9] (6 / 0 / 24) — better retrieval clearly helps C.

Fired signals: two_entity_q 8, ans_in_question 6, thin_evidence 5, ans_not_in_ev 3.
On the 15 fallback questions C F1 37.8 vs D 45.6; on the 15 kept questions C F1 37.3 vs D 44.9 —
the signals did not separate good from bad C answers on this sample.

## Conclusion

With working (context_search-only) retrieval, C′ now **saves tokens vs D (1544 vs 1803/q, −14.4%;
C alone −65%)** and the fallback rate drops from 77% to 50%, but accuracy is **below D** (F1 41.4 vs 45.2,
EM 26.7 vs 33.3). The CIs include 0, so at n = 30 this is not a significant loss, but it is not the v5
"same accuracy, fewer tokens" result either. The v5 accuracy claim stays in-sample only; what replicates
is a token saving at a small (non-significant) accuracy cost.

Caveats: D rows are reused from v6 (same model, prompt, temperature 0). Questions 1–14 were retrieved
before the SSE fix; folding in `hits_to_sentences` strips non-ASCII, so matching is unaffected.

Files: `probe_quota.py`/`.json` (1-call probe), `run_ctxsearch.py` (resumable runner), `ctxsearch.jsonl`,
`analyze.py` → `summary.json`, `analyze.out`, `run.log`, `debug_sse.py` (SSE bug replay).
Reproduce scoring: `.venv/bin/python results/v7_ctxsearch/analyze.py`.
