"""v7: C / C' on the v6 holdout (same 30 questions, seed 20261129) with context_search ONLY.

Meko's free-tier knowledgebase_search cap (1000 lifetime) is used up, so every Meko retrieval here
is context_search(force_source="knowledge_base") on the already-uploaded v6 datapack.
Per question at most 3 calls, no LLM planner (queries are built deterministically):
  1. the question text;
  2-3. up to two follow-up queries, in this order, de-duplicated and skipping titles already retrieved:
       - v4 bridge-hop titles (evidence.mentioned_titles over retrieved sentences + question), then
       - named entities from the question (quoted spans, then capitalised spans, longest first).
Evidence = evidence.select_evidence_ranked(first, followups, [], max_titles=5, max_sents=24) as in v6.
C  = 1 answerer call (ANSWERER_SYS_B) over that evidence (same prompt as v5/v6).
C' = C, unless any UNCHANGED v4 signal (arm_bprime.compute_signals, THIN_SENTS=5) fires -> D.
D  = reused from results/v6_holdout/holdout.jsonl (same model, same prompt, temperature 0).
Any Meko quota error raises MekoQuotaError -> the run stops (no silent empty evidence).
Local CPU Qwen2.5-1.5B Q4_K_M, temperature 0. $0. Resumable (one jsonl row per question)."""
import json, os, re, sys, time, uuid
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from llm_client import LocalLlama
from meko_client import MekoClient, MekoQuotaError, format_search_hits
from evidence import (format_numbered_evidence, hits_to_sentences, mentioned_titles,
                      merge_sentence_lists, select_evidence_ranked, _fold)
from prompts import ANSWERER_SYS_B
from answer_parse import parse_answer
from hotpot_eval import f1_score, exact_match_score
from arm_bprime import compute_signals, SIGNALS, THIN_SENTS

OUT = ROOT / 'results/v7_ctxsearch'
MAX_CALLS = 3
assert SIGNALS == ['thin_evidence', 'two_entity_q', 'ans_not_in_ev', 'empty_answer', 'ans_in_question'] and THIN_SENTS == 5

_STOP = {'what', 'which', 'who', 'whom', 'whose', 'when', 'where', 'why', 'how', 'is', 'are', 'was', 'were', 'did',
         'do', 'does', 'the', 'a', 'an', 'in', 'of', 'on', 'for', 'and', 'or', 'by', 'with', 'from', 'to', 'at',
         'both', 'name', 'this', 'that', 'these', 'those', 'has', 'have', 'had', 'can', 'which'}
_JOIN = {'of', 'the', 'de', 'la', 'von', 'van', 'for', 'in', 'on', 'du', 'le'}

def question_entities(q: str) -> list[str]:
    ents = [m.strip(' ,.') for m in re.findall(r'"([^"]{3,})"', q)]
    toks = re.findall(r"[\w'.&-]+", q.replace('"', ' '))
    spans, cur = [], []
    for i, t in enumerate(toks):
        cap = t[:1].isupper() or t[:1].isdigit()
        if cap and not (i == 0 and t.lower() in _STOP):
            cur.append(t)
        elif cur and t.lower() in _JOIN and i + 1 < len(toks) and toks[i + 1][:1].isupper():
            cur.append(t)
        else:
            if cur: spans.append(' '.join(cur)); cur = []
    if cur: spans.append(' '.join(cur))
    spans = [s.strip(" .,'") for s in spans]
    spans = [s for s in spans if len(s) >= 3 and s.lower() not in _STOP]
    spans.sort(key=lambda s: -len(s))
    out = []
    for s in ents + spans:
        if all(_fold(s) not in _fold(o) for o in out): out.append(s)
    return out

def retrieve(ex, meko, dp, conv):
    q, calls, log = ex['question'], 0, []
    def cs(query):
        nonlocal calls
        calls += 1
        r = meko.call_tool('context_search', {'datapack_id': dp, 'query': query, 'conversation_id': conv,
                           'agent_id': 'planner', 'limit': 8, 'force_source': 'knowledge_base'})
        kb = ((r.get('results') or {}).get('knowledge_base') or []) if isinstance(r, dict) else []
        log.append({'query': query, 'kb_hits': len(kb), 'match_quality': r.get('match_quality') if isinstance(r, dict) else None})
        return r
    r1 = cs(q); last = r1
    first = hits_to_sentences(r1, ex)
    kb_titles = [str(t) for t, _ in ex['context']]
    have = {_fold(t) for t, _, _ in first}
    cands = mentioned_titles(first, kb_titles, q, limit=3) + question_entities(q)
    queries = []
    for c in cands:
        k = _fold(c)
        if not k or k in have or any(k == _fold(x) for x in queries) or _fold(q) == k: continue
        queries.append(c)
        if len(queries) >= MAX_CALLS - 1: break
    follow = []
    for fq in queries:
        r = cs(fq); last = r
        follow = merge_sentence_lists(follow, hits_to_sentences(r, ex))
    assert calls <= MAX_CALLS
    rs = select_evidence_ranked(first, follow, [], ex, max_titles=5, max_sents=24)
    ev = format_numbered_evidence(rs, max_sents=24)
    if ev.startswith('[no numbered'): ev = format_search_hits(last)
    return ev, len(rs), calls, log

def main():
    batch = json.load(open(ROOT / 'results/v6_holdout/holdout_sample.json'))
    dp = json.load(open(ROOT / 'results/v6_holdout/kb_manifest.json'))['datapack_id']
    D = {r['id']: r['D'] for r in map(json.loads, open(ROOT / 'results/v6_holdout/holdout.jsonl'))}
    assert all(e['_id'] in D for e in batch)
    out = OUT / 'ctxsearch.jsonl'
    done = {json.loads(l)['id'] for l in open(out)} if out.exists() else set()
    meko = MekoClient(); meko.initialize()
    llm = None
    for ex in batch:
        if ex['_id'] in done: continue
        t0 = time.time(); q = ex['question']
        try:
            ev, sent_n, calls, log = retrieve(ex, meko, dp, uuid.uuid4().hex)
        except MekoQuotaError as e:
            print('STOP: Meko quota error', e, flush=True)
            json.dump({'stopped_at': ex['_id'], 'done': len(done), 'error': e.payload, 'tool': e.tool},
                      open(OUT / 'quota_stop.json', 'w'), indent=1, ensure_ascii=False)
            sys.exit(3)
        if llm is None: llm = LocalLlama(n_threads=4); llm.default_seed = 0
        c = llm.chat([{'role': 'system', 'content': ANSWERER_SYS_B}, {'role': 'user', 'content':
            f"Evidence:\n{ev}\n\nQuestion: {q}\n\nReturn JSON with the final answer and supporting facts."}], max_tokens=256)
        ca = parse_answer(c['text'], ex)['answer']
        sig = compute_signals(q, ca, ev, sent_n); fired = [s for s in SIGNALS if sig[s]]
        g = ex['answer']
        rec = {'id': ex['_id'], 'type': ex.get('type'), 'question': q, 'gold': g, 'sent_n': sent_n,
               'meko_calls': calls, 'meko_log': log,
               'C': {'answer': ca, 'em': exact_match_score(ca, g), 'f1': f1_score(ca, g), 'tok': c['total_tokens']},
               'D': D[ex['_id']], 'planner_tok': 0, 'signals': sig, 'fired': fired, 'fallback': bool(fired),
               'evidence': ev, 'wall_s': time.time() - t0}
        with open(out, 'a') as f: f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        done.add(ex['_id'])
        print(len(done), ex['_id'], 'calls', calls, 'sent', sent_n, 'C', round(rec['C']['f1'], 2), 'D', round(rec['D']['f1'], 2),
              'fb', fired, f"{rec['wall_s']:.0f}s", flush=True)
    print('DONE', len(done), flush=True)

if __name__ == '__main__': main()
