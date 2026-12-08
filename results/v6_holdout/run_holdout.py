"""v6 held-out check of the v5 C' policy on NEW HotpotQA distractor-dev questions.

- Questions: data/hotpot_dev_distractor.parquet minus the 50 ids in data/hotpot_sample50.json,
  random.Random(SEED).sample(pool, N) with SEED=20261129, N=30 (fixed before any run).
- Paragraphs of the new questions go to a NEW Meko datapack (same upload path as run_benchmark.py).
- Retrieval = exactly the v4 arm_b evidence path (knowledgebase_search + context_search on the
  question, bridge-hop knowledgebase_search on mentioned titles, planner LLM call -> sub-question
  knowledgebase_search, select_evidence_ranked max 24) -> texts.retrieved_researcher as used by v5 C.
  Skipped (they do not change the evidence): researcher/answerer 3-agent calls, memory_add/search,
  conversation_add_message, track_token_usage.
- C  = 1 answerer call (ANSWERER_SYS_B) over that evidence (as results/v5/arm_c_1call.py).
- D  = 1 answerer call (ANSWERER_SYS) over the full 10 paragraphs (as results/v5/fill_direct.py).
- C' = C, but if any of the UNCHANGED v4 signals (arm_bprime.compute_signals, THIN_SENTS=5, all 5)
  fires on C's answer, use D. Nothing is tuned on these questions.
Local CPU Qwen2.5-1.5B Q4_K_M, temperature 0. $0. Resumable: one jsonl row per question."""
import json, sys, time, random, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from hotpot_loader import load_parquet, paragraphs_text, context_markdown
from llm_client import LocalLlama
from meko_client import MekoClient, format_search_hits
from evidence import (format_numbered_evidence, hits_to_sentences, mentioned_titles,
                      merge_sentence_lists, select_evidence_ranked)
from prompts import ANSWERER_SYS, ANSWERER_SYS_B, PLANNER_SYS
from answer_parse import parse_answer
from hotpot_eval import f1_score, exact_match_score
from arm_bprime import compute_signals, SIGNALS, THIN_SENTS

SEED, N = 20261129, int(os.environ.get('HOLDOUT_N', '30'))
OUT = ROOT / 'results/v6_holdout'
DP_NAME = 'ctxcon-hotpot-holdout-v6'
assert SIGNALS == ['thin_evidence', 'two_entity_q', 'ans_not_in_ev', 'empty_answer', 'ans_in_question'] and THIN_SENTS == 5

def sample():
    p = OUT / 'holdout_sample.json'
    if p.exists(): return json.load(open(p))
    old = {e['_id'] for e in json.load(open('data/hotpot_sample50.json'))}
    pool = [e for e in load_parquet('data/hotpot_dev_distractor.parquet') if e['_id'] not in old]
    batch = random.Random(SEED).sample(pool, N)
    assert not ({e['_id'] for e in batch} & old)
    json.dump(batch, open(p, 'w')); return batch

def safe(fn, *a):
    try: return fn(*a), None
    except Exception as e: return None, f'{type(e).__name__}: {e}'

def retrieve(ex, llm, meko, dp):
    """Copy of the arm_b.py evidence path up to texts['retrieved_researcher']."""
    q, qid, errs = ex['question'], ex['_id'], []
    conv, e = safe(meko.conversation_create, dp, f'hotpot {qid}', 'planner')
    if e: errs.append(e); conv = f'local-{qid}'
    hits, e = safe(meko.knowledgebase_search, dp, q, conv, 'planner', 10); e and errs.append(e)
    extra = []
    ctx, e2 = safe(meko.context_search, dp, q, conv, 'planner', 8)
    if e2: errs.append(e2)
    else: extra.append(ctx)
    if hits is None and extra: hits = extra[0]
    first = hits_to_sentences(hits, ex)
    for x in extra: first = merge_sentence_lists(first, hits_to_sentences(x, ex))
    kb_titles = [str(t) for t, _ in ex['context']]
    hop_titles = mentioned_titles(first, kb_titles, q, limit=3); hop = []
    for ht in hop_titles:
        hh, e = safe(meko.knowledgebase_search, dp, ht, conv, 'planner', 4)
        if e: errs.append(e); continue
        hop = merge_sentence_lists(hop, [x for x in hits_to_sentences(hh, ex) if x[0] == ht])
    ps = select_evidence_ranked(first, hop, [], ex, max_titles=4, max_sents=14)
    retrieved = format_numbered_evidence(ps, max_sents=14)
    if retrieved.startswith('[no numbered'): retrieved = format_search_hits(hits)
    p = llm.chat([{'role': 'system', 'content': PLANNER_SYS}, {'role': 'user', 'content':
        f"Retrieved context (numbered sentences only, not the full document):\n{retrieved}\n\nQuestion: {q}\n\nList the sub-questions."}], max_tokens=256)
    subqs = [ln.strip(' -.0123456789)') for ln in p['text'].splitlines() if ln.strip()]
    subqs = [s for s in subqs if len(s) > 8][:4] or [q]
    sub = []
    for sq in subqs:
        h, e = safe(meko.knowledgebase_search, dp, sq, conv, 'researcher', 6); e and errs.append(e)
        sub = merge_sentence_lists(sub, hits_to_sentences(h, ex)); hits = h
    rs = select_evidence_ranked(first, hop, sub, ex, max_titles=5, max_sents=24)
    ev = format_numbered_evidence(rs, max_sents=24)
    if ev.startswith('[no numbered'): ev = format_search_hits(hits)
    return ev, len(rs), p['total_tokens'], errs

def main():
    batch = sample(); print('n', len(batch), 'seed', SEED, flush=True)
    meko = MekoClient(); meko.initialize()
    dp = meko.ensure_datapack(DP_NAME, description='ContextCon v6 held-out HotpotQA check (local, not a submission)')
    man_p = OUT / 'kb_manifest.json'
    man = json.load(open(man_p)) if man_p.exists() else {}
    if not (man.get('datapack_id') == dp and man.get('state') == 'completed' and man.get('n') == len(batch)):
        content = ('\n'.join(['# HotpotQA distractor contexts for ContextCon Theme 08 (v6 holdout)\n'] +
                   [context_markdown(ex) + '\n' for ex in batch])).encode()
        print('uploading', len(content), 'bytes', flush=True)
        st = meko.upload_knowledge_file(dp, 'hotpot_holdout_v6.md', content, timeout_s=300)
        man = {'datapack_id': dp, 'name': DP_NAME, 'n': len(batch), 'bytes': len(content),
               'state': st.get('state') if isinstance(st, dict) else st, 'status': st}
        json.dump(man, open(man_p, 'w'), indent=1); print('KB', man['state'], flush=True)
    out = OUT / 'holdout.jsonl'
    done = {json.loads(l)['id'] for l in open(out)} if out.exists() else set()
    llm = LocalLlama(n_threads=4); llm.default_seed = 0
    for ex in batch:
        if ex['_id'] in done: continue
        t0 = time.time(); q = ex['question']
        ev, sent_n, plan_tok, errs = retrieve(ex, llm, meko, dp)
        c = llm.chat([{'role': 'system', 'content': ANSWERER_SYS_B}, {'role': 'user', 'content':
            f"Evidence:\n{ev}\n\nQuestion: {q}\n\nReturn JSON with the final answer and supporting facts."}], max_tokens=256)
        ca = parse_answer(c['text'], ex)['answer']
        d = llm.chat([{'role': 'system', 'content': ANSWERER_SYS}, {'role': 'user', 'content':
            f"Paragraphs:\n{paragraphs_text(ex)}\n\nQuestion: {q}\n\nReturn JSON with the final answer and supporting facts."}], max_tokens=256)
        da = parse_answer(d['text'], ex)['answer']
        sig = compute_signals(q, ca, ev, sent_n); fired = [s for s in SIGNALS if sig[s]]
        g = ex['answer']
        rec = {'id': ex['_id'], 'type': ex.get('type'), 'question': q, 'gold': g, 'sent_n': sent_n,
               'C': {'answer': ca, 'em': exact_match_score(ca, g), 'f1': f1_score(ca, g), 'tok': c['total_tokens']},
               'D': {'answer': da, 'em': exact_match_score(da, g), 'f1': f1_score(da, g), 'tok': d['total_tokens']},
               'planner_tok': plan_tok, 'signals': sig, 'fired': fired, 'fallback': bool(fired),
               'meko_errors': errs, 'evidence': ev, 'wall_s': time.time() - t0}
        with open(out, 'a') as f: f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        done.add(ex['_id'])
        print(len(done), ex['_id'], 'C', rec['C']['f1'], 'D', rec['D']['f1'], 'fb', fired, f"{rec['wall_s']:.0f}s err{len(errs)}", flush=True)

if __name__ == '__main__': main()
