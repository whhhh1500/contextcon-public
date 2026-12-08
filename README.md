# Evidence First: Meko as a Token Budget for Multi-Agent QA

**ContextCon: Remember Everything — Theme 08, Token efficiency.**
Agents answer from a few sentences retrieved through Meko. They pay for the full context only when the model
is unsure of its own answer.

## The problem

Multi-agent pipelines are expensive because every agent re-reads everything. In a standard
planner → researcher → answerer loop on HotpotQA, each agent gets all 10 source paragraphs plus everything the
upstream agents wrote. That comes to **5,307 LLM tokens per question**. Most of those tokens are distractor
paragraphs and repeated handoffs.

Retrieval cuts the context, but retrieval misses. When it does, a cheap answer becomes a wrong answer. The real
question for Theme 08 is how many tokens you can save without losing accuracy, measured honestly.

## The approach

1. **Store once, retrieve per question.** All source paragraphs are uploaded once to a Meko datapack
   knowledge base. For each question, Meko returns a small set of relevant chunks. The harness maps them back
   to numbered source sentences, so answers can cite `(title, sentence_id)`.
2. **Answer from evidence (C).** One answerer call sees only the Meko evidence, about 600–700 tokens instead
   of ~1,750 for the full context.
3. **Gate on confidence and fall back (C″).** We read the token log-probabilities of the answer span.
   `ans_minp` is the lowest token probability in the answer. If `ans_minp < 0.6`, we discard the cheap answer
   and make one full-context call (D). The rule is one signal and one threshold. It was frozen in a commit
   before the holdout was evaluated (`results/v8_gate/GATE_FROZEN`).

We got here by measuring step by step. Collapsing the 3-agent loop into one full-context call (D) already cut
tokens by 67% with no loss in accuracy. So D, not the 3-agent loop, is the honest baseline that Meko has to beat.

```mermaid
flowchart LR
    P[Source paragraphs] -->|upload once<br/>Datapack REST API| KB[(Meko datapack<br/>knowledge base)]
    Q[Question] --> R[Meko retrieval<br/>knowledgebase_search /<br/>context_search]
    KB --> R
    R --> E[Numbered evidence<br/>title, sent_id]
    E --> C[Answerer C<br/>evidence only, 1 call]
    C --> G{ans_minp ≥ 0.6?}
    G -- yes --> A1[Answer from C<br/>~630–670 tokens]
    G -- no --> D[Answerer D<br/>full context, 1 call]
    D --> A2[Answer from D]
    C -. track_token_usage,<br/>conversation_* .-> KB
```

## Results

Setup: HotpotQA distractor dev set, local CPU model **Qwen2.5-1.5B-Instruct (Q4_K_M, llama.cpp)**,
temperature 0, $0 API cost. Tokens are the local LLM's prompt + completion tokens per question. Meko's
server-side retrieval is not counted. Every number below is produced by `python3 make_report.py` from
committed per-question logs.

**Holdout set: 30 new questions (seed 20261129), evaluated once with the frozen rule.** This is the result we stand behind.

| Arm | EM | F1 | LLM tokens / q | saving vs D | fallback |
|---|---:|---:|---:|---:|---:|
| D: 1 call, full context (no Meko) | 33.3 | 45.2 | 1803 | — | — |
| C: 1 call, Meko evidence only | 26.7 | 37.5 | 631 | **65.0%** | — |
| C′: C, fallback to D on heuristic signals | 26.7 | 41.4 | 1544 | 14.4% | 50% |
| **C″: C, fallback to D iff `ans_minp < 0.6`** | 30.0 | 41.9 | 1534 | **14.9%** | 50% |

Paired bootstrap of F1 (10k resamples, 95% CI): C″ − D = −3.3 [−10.0, 0.0]; C − D = −7.7 [−22.2, +7.3].

**Design set: 50 questions (seed 0), in-sample.** The C″ threshold was chosen on this set, so treat it as optimistic.

| Arm | EM | F1 | LLM tokens / q | saving vs D | fallback |
|---|---:|---:|---:|---:|---:|
| A: 3 agents, full context (no Meko) | 52.0 | 62.1 | 5307 | — | — |
| D: 1 call, full context (no Meko) | 56.0 | 62.5 | 1746 | — | — |
| C: 1 call, Meko evidence only | 52.0 | 62.1 | 668 | 61.8% | — |
| C′: C, fallback to D on heuristic signals | 54.0 | 64.4 | 1290 | 26.1% | 40% |
| C″: C, fallback to D iff `ans_minp < 0.6` | 58.0 | 66.2 | 1268 | 27.4% | 36% |
| C″ with leave-one-out threshold | 54.0 | 62.2 | 1200 | 31.3% | 32% |

**What the numbers say**

- **Tokens: the saving holds on new questions.** Meko evidence alone uses 65% fewer tokens than full context.
  With the safety fallback, the saving is 15%.
- **Accuracy: slightly lower, not significantly.** On the holdout, C″ is 3.3 F1 below D, and the CI touches
  zero. The in-sample accuracy gain (66.2 vs 62.5) did **not** replicate. The leave-one-out estimate (62.2)
  already suggested it was mostly threshold fit.
- **The gate ranks answers but does not pick winners.** `ans_minp` separates good C answers from bad ones (AUC
  0.76 design, 0.69 holdout). But questions where C is unsure are usually hard for D as well, so most fallbacks
  end in ties.

**Limitations.** The model is a small 1.5B model running on CPU, and n = 50 / 30 is small. Only 7 of the 30
holdout questions differ between C and D, so no gate can show a significant gain at this size. Design-set
evidence came from `knowledgebase_search`; holdout evidence came from `context_search` (see *How we use Meko*).
Supporting-fact scores are weak in every arm and are not claimed.

## Quick start

`make_report.py` needs only Python 3.9+. Live runs need about 4 GB RAM, 1.1 GB disk for the model and a free Meko account.

```bash
git clone https://github.com/whhhh1500/contextcon-public && cd contextcon-public
python3 make_report.py          # re-scores committed logs and prints the tables above (stdlib only)
```

`make_report.py` makes no Meko or LLM calls. It re-runs every scoring script on the committed per-question
logs in a scratch copy, checks that the outputs match the committed JSON summaries, and writes `results/REPORT.md`.

To re-run the experiments live:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Local model: Qwen2.5-1.5B-Instruct-Q4_K_M.gguf from https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF
mkdir -p models && mv /path/to/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf models/
```

Create `.meko.env` (git-ignored, `chmod 600`) with a key from [cloud.mekodata.ai](https://cloud.mekodata.ai):

```
MEKO_API_KEY=mko_tkn_your_key_here
```

```bash
# HotpotQA distractor dev (needed for the holdout sample)
curl -L -o data/hotpot_dev_distractor.parquet \
  https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/main/distractor/validation-00000-of-00001.parquet

# Design set (50 questions in data/hotpot_sample50.json)
python run_benchmark.py --n 50 --seed 0 --arm a --llm-seed 0 --outdir results/v3/seed0     # A: 3-agent full context
BP_FALLBACK_MODE=direct BP_THIN_SENTS=5 \
python run_benchmark.py --n 50 --seed 0 --arm bp --llm-seed 0 --outdir results/v4/seed0    # Meko upload + retrieval
python results/v5/arm_c_1call.py      # C: 1 call over the cached Meko evidence
python results/v5/fill_direct.py      # D: 1 call over the full context
python results/v8_gate/run_lp.py design    # C with answer log-probs -> ans_minp

# Holdout (30 new questions, seed 20261129)
python results/v6_holdout/run_holdout.py     # sample, upload to a new datapack, D
python results/v7_ctxsearch/run_ctxsearch.py # context_search evidence, C and C′
python results/v8_gate/run_lp.py holdout     # ans_minp on the holdout (only after the rule is frozen)

python3 make_report.py
```

The live runs overwrite the committed logs in place, so `git diff results/` shows any drift.
The scripts resume from their `*.jsonl` logs. Uploading reuses an existing datapack with the same name.

## Repository layout

```
meko_client.py        Meko client: Datapack REST (create, KB upload) + MCP JSON-RPC over SSE; raises MekoQuotaError
run_benchmark.py      A/B harness: arms A (3-agent full context), B (3-agent Meko), B′/bp (Meko + fallback)
arm_a.py arm_b.py arm_bprime.py   agent loops per arm; arm_bprime.compute_signals = heuristic fallback signals
evidence.py           maps Meko hits to numbered (title, sent_id) evidence; ranking / selection
llm_client.py prompts.py answer_parse.py   local llama.cpp wrapper, prompts, JSON answer parsing
hotpot_loader.py hotpot_eval.py            HotpotQA sampling and official EM / F1 / SP metrics
make_report.py        one-command reproduction of all reported numbers (no Meko, no LLM)
data/                 fixed 50-question sample (seed 0)
results/v5/           1-call arms C, D, C′ on the design set
results/v6_holdout/   30 held-out questions, D, first holdout attempt
results/v7_ctxsearch/ holdout re-run with context_search retrieval
results/v8_gate/      ans_minp gate: design, frozen rule, single holdout evaluation
results/v1..v4/       earlier 3-agent iterations (kept for the record)
docs/                 demo script and submission draft
```

Each `results/v*/RESULTS.md` covers one iteration: what changed, the full table and the caveats.

## How we use Meko

| Meko feature | Use in this project |
|---|---|
| Datapack REST API | `POST /datapacks`, then KB upload (`knowledge-bases/upload-url` → `document-status`). One datapack per question set. The design set has 495 indexed chunks. |
| `knowledgebase_search` (MCP) | Main evidence retrieval for the design set (planner and per-sub-question searches). |
| `context_search` (MCP) | Holdout retrieval with `force_source="knowledge_base"`: at most 3 calls per question (question text, then bridge-entity titles and named entities). Mean 2.47 calls per question. |
| `memory_add` / `memory_search` | In the 3-agent arm, the researcher writes evidence to shared memory and the answerer reads it back. |
| `conversation_create` / `conversation_add_message` | One conversation per question, so every retrieval and message is traceable. |
| `track_token_usage` | Every agent's local LLM token counts are reported back to Meko. |

MCP endpoint: `https://mcp.mekodata.ai/mcp`. The key is read from `MEKO_API_KEY` or `.meko.env` and is never printed or logged.

**Free-tier note.** The free tier caps `knowledgebase_search`. We used up that allowance during the design runs,
and the first holdout attempt (v6) got degraded or empty evidence (5 of 30 questions had none). Two fixes followed:

1. `meko_client` now raises `MekoQuotaError` on any tier, limit or quota error and never treats it as an empty
   result. Runners stop instead of answering from nothing.
2. Retrieval switched to `context_search(force_source="knowledge_base")`, which still works on the free tier.
   It returns about 1.7 chunks per call, so we issue up to three targeted queries per question.

We also fixed an SSE decoding bug: Meko's `text/event-stream` replies were decoded as Latin-1 and split inside
JSON strings. They are now decoded as UTF-8. The v6 holdout numbers are kept for the record, and all claims use v7/v8.

## License

MIT for the code. HotpotQA data © its authors (CC BY-SA 4.0).
