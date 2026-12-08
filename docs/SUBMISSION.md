# HackerEarth submission draft — ContextCon: Remember Everything

Status: draft. Not submitted. Fill the placeholders when the repository is made public and the video is uploaded.

| Field | Value |
|---|---|
| Team | Sai’s Team 2 (1 member, GitHub @whhhh1500) |
| Theme | **08 — Token efficiency: Do More With Fewer Tokens** |
| Project name | Evidence First: Meko as a Token Budget for Multi-Agent QA |
| Tagline (one line) | Agents answer from a few Meko-retrieved sentences and pay for the full context only when they are unsure. On new questions this cut LLM tokens by 65% (evidence only) and 15% (with a confidence fallback). |
| Repository | https://github.com/whhhh1500/contextcon-public (public snapshot of the private working repo) |
| Demo video | https://github.com/whhhh1500/contextcon-public/blob/main/docs/demo/contextcon_demo.mp4 (3:07, English TTS narration with burned-in subtitles; swap for a YouTube link if the form requires YouTube) |
| Documentation | README.md (architecture, Meko usage, metrics); `results/REPORT.md`; `results/v*/RESULTS.md` |
| Tech stack | Python 3, Meko Cloud (Datapack REST API + MCP: knowledgebase_search, context_search, memory_add/search, conversation_create/add_message, track_token_usage), llama.cpp (llama-cpp-python), Qwen2.5-1.5B-Instruct Q4_K_M on CPU, HotpotQA, pyarrow |

## Description

**Problem.** Multi-agent pipelines re-send the same context to every agent. On HotpotQA, a
planner → researcher → answerer loop spends 5,307 LLM tokens per question, mostly on distractor paragraphs and
repeated handoffs.

**What we built.** The source documents go into a Meko datapack once. For each question, Meko retrieval
returns a few chunks, which we map back to numbered source sentences. A single answerer call uses only that
evidence. If the lowest token probability in the model's answer is below 0.6, the system falls back to one
full-context call. In the multi-agent pipeline, every agent step is logged to a Meko conversation and its token use reported with `track_token_usage`.

**How we measured.** All arms use the same local model at temperature 0. We report EM / F1 and LLM tokens per
question against a strong one-call full-context baseline, not just the wasteful 3-agent loop. The fallback rule
was designed on 50 questions, frozen in a commit, and evaluated once on 30 new questions. One command
(`python3 make_report.py`) re-scores every committed per-question log and rebuilds all tables, with no API calls.

**Results (holdout, n = 30).** Meko evidence alone: 631 vs 1,803 tokens per question (−65.0%), F1 37.5 vs 45.2.
With the confidence fallback: 1,534 tokens (−14.9%), F1 41.9 vs 45.2, paired-bootstrap difference −3.3
[−10.0, 0.0]. The token saving replicated. The in-sample accuracy gain did not, and we say so.

**Use of Meko.** Datapacks and the knowledge base as the shared evidence store, MCP retrieval
(`knowledgebase_search`, then `context_search` with `force_source="knowledge_base"` once the free-tier search
allowance ran out), shared memory between agents (`memory_add` / `memory_search`), conversation traces and
token tracking. The client fails loudly on Meko quota errors so that empty retrieval can never pass as evidence.

**Limitations.** Small 1.5B CPU model, n = 50 / 30, single benchmark (HotpotQA). The accuracy difference is
not significant in either direction.

## Before pressing submit

- [ ] Re-read the final Terms & Conditions. The page said "will be published" as of 2026-11-13. Check the eligibility and prize clauses.
- [ ] Deadline: treat **2027-01-18 01:30 UTC+8** (registration e-mail) as the hard cutoff. The landing page says 2027-01-18 15:59 UTC+8.
- [ ] Make the repository public (internal notes NOTES.md / BUILD_BRIEF.md / THEMES.txt removed from the tree on 2026-11-29; publish from a squashed orphan branch so they are not in history).
- [ ] Record and upload the video (see `docs/DEMO_SCRIPT.md`), then paste the URL above.
- [ ] Run `python3 make_report.py` on a fresh clone and confirm all six checks print `OK`.
- [ ] If the form asks whether the organisers may contact us for marketing, answer "No".
