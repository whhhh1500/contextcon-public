"""Offline probe: cheap full-context fallbacks vs full A, on v3 seed0 B rows. Local CPU only."""
import json, sys, time
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2]))
from llm_client import LocalLlama
from hotpot_loader import paragraphs_text
from prompts import ANSWERER_SYS
from answer_parse import parse_answer
from hotpot_eval import f1_score, exact_match_score
data = {e['_id']: e for e in json.load(open('data/hotpot_sample50.json'))}
B = [json.loads(l) for l in open('results/v3/seed0/arm_b.jsonl') if l.strip()]
out = 'results/v4/probe/probe_seed0.jsonl'
done = set()
try:
    done = {json.loads(l)['id'] for l in open(out)}
except FileNotFoundError:
    pass
llm = LocalLlama(); llm.default_seed = 0
for b in B:
    if b['id'] in done: continue
    ex = data[b['id']]; paras = paragraphs_text(ex); q = ex['question']
    rec = {'id': b['id']}
    u1 = f"Paragraphs:\n{paras}\n\nQuestion: {q}\n\nReturn JSON with the final answer and supporting facts."
    r1 = llm.chat([{"role": "system", "content": ANSWERER_SYS}, {"role": "user", "content": u1}], max_tokens=256)
    u2 = (f"Paragraphs:\n{paras}\n\nQuestion: {q}\n\nPlanner output:\n{b['texts']['planner']}\n\n"
          f"Researcher output (from a partial retrieval; may be incomplete):\n{b['texts']['researcher']}\n\n"
          "Return JSON with the final answer and supporting facts.")
    r2 = llm.chat([{"role": "system", "content": ANSWERER_SYS}, {"role": "user", "content": u2}], max_tokens=256)
    for k, r in (('direct', r1), ('reuse', r2)):
        p = parse_answer(r['text'], ex)
        rec[k] = {'answer': p['answer'], 'f1': f1_score(p['answer'], ex['answer']), 'em': exact_match_score(p['answer'], ex['answer']), 'tok': r['total_tokens']}
    with open(out, 'a') as f: f.write(json.dumps(rec) + '\n')
    print(len(done), rec, flush=True); done.add(b['id'])
print('PROBE_DONE', flush=True)
