"""v5 Arm C: single answerer call over the Meko-retrieved numbered evidence cached from the
v4 seed0 B run (texts.retrieved_researcher; same Meko KB/search, no new Meko calls).
This is the like-for-like counterpart of the 1-call full-context 'direct' arm. Local CPU, resumable."""
import json, sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from llm_client import LocalLlama
from prompts import ANSWERER_SYS_B
from answer_parse import parse_answer
from hotpot_eval import f1_score, exact_match_score
data = {e['_id']: e for e in json.load(open('data/hotpot_sample50.json'))}
R = [json.loads(l) for l in open('results/v4/seed0/arm_bprime.jsonl')]
out = 'results/v5/arm_c.jsonl'
try: done = {json.loads(l)['id'] for l in open(out)}
except FileNotFoundError: done = set()
llm = LocalLlama(n_threads=4); llm.default_seed = 0
for r in R:
    if r['id'] in done: continue
    ex = data[r['id']]; ev = r['texts']['retrieved_researcher']
    u = f"Evidence:\n{ev}\n\nQuestion: {ex['question']}\n\nReturn JSON with the final answer and supporting facts."
    a = llm.chat([{"role": "system", "content": ANSWERER_SYS_B}, {"role": "user", "content": u}], max_tokens=256)
    p = parse_answer(a['text'], ex)
    rec = {'id': r['id'], 'answer': p['answer'], 'f1': f1_score(p['answer'], ex['answer']), 'em': exact_match_score(p['answer'], ex['answer']),
           'tok': a['total_tokens'], 'sent_n': r['texts'].get('researcher_sent_n', 0), 'evidence': ev}
    open(out, 'a').write(json.dumps(rec) + '\n'); print(len(done) + 1, rec['id'], rec['answer'], rec['f1'], rec['tok'], flush=True); done.add(r['id'])
