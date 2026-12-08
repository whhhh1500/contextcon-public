"""v5 like-for-like: 1-call full context (no Meko) vs 1-call Meko evidence (C) vs C' = C with
the unchanged v4 label-free fallback signals (recomputed on C's answer) escalating to 1-call full context."""
import json, sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from arm_bprime import compute_signals, SIGNALS
R = [json.loads(l) for l in open('results/v4/seed0/arm_bprime.jsonl')]
A = {r['id']: r for r in map(json.loads, open('results/v3/seed0/arm_a.jsonl'))}
C = {r['id']: r for r in map(json.loads, open('results/v5/arm_c.jsonl'))}
D = {}
for f in ('results/v4/probe/probe_seed0.jsonl', 'results/v5/direct_fill.jsonl'):
    for l in open(f): r = json.loads(l); D[r['id']] = r['direct']
for r in R:
    if r['fallback'] and r['id'] not in D:
        D[r['id']] = {'f1': r['metrics']['f1'], 'em': r['metrics']['em'], 'tok': sum(u['total_tokens'] for u in r['usages'] if u['agent'] == 'answerer_fallback')}
ids = [r['id'] for r in R if r['id'] in C]; n = len(ids)
def agg(get):
    xs = [get(i) for i in ids]; return {k: sum(x[k] for x in xs)/n for k in xs[0]}
q = {r['id']: r['question'] for r in R}
res = {'n': n,
  'A_3agent_full': agg(lambda i: {'em': 100*A[i]['metrics']['em'], 'f1': 100*A[i]['metrics']['f1'], 'tok': A[i]['total_tokens'], 'fb': 0}),
  'v4_Bprime_3agent_meko': agg(lambda i: {'em': 100*next(r for r in R if r['id']==i)['metrics']['em'], 'f1': 100*next(r for r in R if r['id']==i)['metrics']['f1'], 'tok': next(r for r in R if r['id']==i)['total_tokens'], 'fb': 100*next(r for r in R if r['id']==i)['fallback']}),
  'D_1call_full': agg(lambda i: {'em': 100*D[i]['em'], 'f1': 100*D[i]['f1'], 'tok': D[i]['tok'], 'fb': 0}),
  'C_1call_meko': agg(lambda i: {'em': 100*C[i]['em'], 'f1': 100*C[i]['f1'], 'tok': C[i]['tok'], 'fb': 0})}
def cprime(i):
    c = C[i]; s = compute_signals(q[i], c['answer'], c['evidence'], c['sent_n'] or 0)
    go = any(s[k] for k in SIGNALS)
    return {'em': 100*(D[i]['em'] if go else c['em']), 'f1': 100*(D[i]['f1'] if go else c['f1']), 'tok': c['tok'] + (D[i]['tok'] if go else 0), 'fb': 100*go}
res['Cprime_1call_meko_fallback'] = agg(cprime)
json.dump(res, open('results/v5/compare_1call.json', 'w'), indent=1)
base = res['D_1call_full']['tok']; atok = res['A_3agent_full']['tok']
print(f"n={n}  | {'arm':34s}|  EM  |  F1  | tok/q | vs A | vs D(1-call full) | fallback")
for k, s in res.items():
    if k == 'n': continue
    print(f"| {k:34s}| {s['em']:4.1f} | {s['f1']:4.1f} | {s['tok']:6.0f} | {100*(1-s['tok']/atok):5.1f}% | {100*(1-s['tok']/base):6.1f}% | {s['fb']:.0f}%")
