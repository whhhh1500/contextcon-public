"""v5: fill full-context 'direct' answerer outputs for the v4 seed0 questions that had
no fallback and no probe row, so every question has a cached B answer and a cached
direct answer. Local CPU only, resumable. temperature=0 -> seeds are identical."""
import json, sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from llm_client import LocalLlama
from hotpot_loader import paragraphs_text
from prompts import ANSWERER_SYS
from answer_parse import parse_answer
from hotpot_eval import f1_score, exact_match_score
data = {e['_id']: e for e in json.load(open('data/hotpot_sample50.json'))}
have = {json.loads(l)['id'] for l in open('results/v4/probe/probe_seed0.jsonl')}
R = [json.loads(l) for l in open('results/v4/seed0/arm_bprime.jsonl')]
out = 'results/v5/direct_fill.jsonl'
try: done = {json.loads(l)['id'] for l in open(out)}
except FileNotFoundError: done = set()
llm = LocalLlama(n_threads=4); llm.default_seed = 0
for r in R:
    if r['id'] in have or r['fallback'] or r['id'] in done: continue
    ex = data[r['id']]
    u = f"Paragraphs:\n{paragraphs_text(ex)}\n\nQuestion: {ex['question']}\n\nReturn JSON with the final answer and supporting facts."
    a = llm.chat([{"role": "system", "content": ANSWERER_SYS}, {"role": "user", "content": u}], max_tokens=256)
    p = parse_answer(a['text'], ex)
    rec = {'id': r['id'], 'direct': {'answer': p['answer'], 'f1': f1_score(p['answer'], ex['answer']), 'em': exact_match_score(p['answer'], ex['answer']), 'tok': a['total_tokens']}}
    open(out, 'a').write(json.dumps(rec) + '\n'); print(len(done) + 1, rec, flush=True); done.add(r['id'])
