# Demo video script (target 4:30, hard limit 5:00)

Format: screen recording at 1080p with voice-over. Terminal font ≥ 16 pt. Every number on screen comes from
`python3 make_report.py`. Do not quote any figure that the report does not print.

| # | Time | On screen | Voice-over |
|---|---|---|---|
| 1 | 0:00–0:25 (25 s) | Title card: "Evidence First: Meko as a token budget for multi-agent QA". Below it: "ContextCon · Theme 08 Token efficiency". | "Multi-agent systems burn tokens because every agent re-reads everything. This project measures how much of that Meko can remove, and what it costs in accuracy." |
| 2 | 0:25–0:55 (30 s) | Design-set table, with row A (3 agents, 5,307 tokens per question) highlighted. Then a HotpotQA question with its 10 paragraphs scrolling past. | "The baseline is a planner, researcher and answerer on HotpotQA. Each agent gets all ten paragraphs plus every upstream message. That is about 5,300 tokens per question. Collapsing it to one full-context call, D, already costs 1,746 tokens at the same accuracy, so D is the honest baseline Meko has to beat." |
| 3 | 0:55–1:40 (45 s) | README mermaid diagram. Then the Meko console: the datapack, the uploaded knowledge base and its chunk count. | "The source paragraphs are uploaded once to a Meko datapack. For each question, Meko retrieval returns a few chunks, and we map them back to numbered source sentences. One answerer call, C, sees only that evidence. Every call is logged to a Meko conversation and reported with track_token_usage." |
| 4 | 1:40–2:20 (40 s) | Terminal: one live question through C, with retrieval queries, numbered evidence, the answer and its token count. Then `ans_minp` printed for that answer. | "Retrieval sometimes misses. So we read the model's own token probabilities on the answer span. If the weakest token is below 0.6, we throw the cheap answer away and make one full-context call. That is C double-prime. One signal, one threshold, frozen in a commit before we looked at the holdout." |
| 5 | 2:20–3:20 (60 s) | Terminal: `python3 make_report.py`. The six `OK` re-scoring lines appear, then the holdout table. Highlight C 631 tokens / 65.0% and C″ 1534 tokens / 14.9%, then the bootstrap line C″ − D −3.3 [−10.0, 0.0]. | "Here is every number, rebuilt from the per-question logs with no API calls. On 30 new questions, Meko evidence alone uses 65% fewer tokens than full context. With the safety fallback, it uses 15% fewer. Accuracy is 3.3 F1 lower. That gap is not significant, but it is not a gain either. We report it as it is." |
| 6 | 3:20–3:50 (30 s) | Design-set table next to the holdout table, with the C″ in-sample row (66.2 F1) and the leave-one-out row (62.2) highlighted. | "On the 50 design questions, the gate looked like it improved accuracy. Leave-one-out and the holdout both say that was threshold fit. The token saving is what replicated." |
| 7 | 3:50–4:15 (25 s) | `meko_client.py`: the `MekoQuotaError` path and the `context_search(force_source="knowledge_base")` call. | "We also hit Meko's free-tier search limit mid-experiment. The client now fails loudly on quota errors instead of answering from empty evidence, and the holdout runs on context_search, which still works on the free tier." |
| 8 | 4:15–4:30 (15 s) | Closing card: repository URL, `python3 make_report.py`, limitations line: "1.5B local model, n = 50 / 30". | "Everything runs on a laptop CPU at zero API cost, and one command reproduces it. Thanks for watching." |

## Recording checklist

- Run `python3 make_report.py` once before recording so the outputs are warm. Record segment 5 live.
- Segment 4 needs a working Meko key. If the free-tier allowance is used up, replay a logged question from
  `results/v7_ctxsearch/ctxsearch.jsonl` and label it on screen as "replayed from log".
- Keep `.meko.env`, browser tabs with account pages and the API-key screen off camera.
- Upload as unlisted (YouTube or Loom). Check the final length is under 5:00.
