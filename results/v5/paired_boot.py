"""Paired bootstrap (10k, question resampling) for F1 differences in v5."""
import json, random, sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from arm_bprime import compute_signals, SIGNALS
R = [json.loads(l) for l in open('results/v4/seed0/arm_bprime.jsonl')]
A = {r['id']: r['metrics']['f1'] for r in map(json.loads, open('results/v3/seed0/arm_a.jsonl'))}
C = {r['id']: r for r in map(json.loads, open('results/v5/arm_c.jsonl'))}
D = {}
for f in ('results/v4/probe/probe_seed0.jsonl', 'results/v5/direct_fill.jsonl'):
    for l in open(f): r = json.loads(l); D[r['id']] = r['direct']['f1']
for r in R:
    if r['fallback'] and r['id'] not in D: D[r['id']] = r['metrics']['f1']
CP = {}
for r in R:
    c = C[r['id']]; s = compute_signals(r['question'], c['answer'], c['evidence'], c['sent_n'] or 0)
    CP[r['id']] = D[r['id']] if any(s[k] for k in SIGNALS) else c['f1']
ids = list(CP); rng = random.Random(0); out = {}
for name, X, Y in (("C'-A", CP, A), ("C'-D", CP, D), ("C-D", {i: C[i]['f1'] for i in ids}, D)):
    d = [X[i] - Y[i] for i in ids]; m = sum(d) / len(d)
    bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(10000))
    out[name] = {'mean': 100*m, 'ci95': [100*bs[250], 100*bs[9749]], 'wins': sum(x > 0 for x in d), 'losses': sum(x < 0 for x in d)}
    print(name, out[name])
json.dump(out, open('results/v5/paired_boot.json', 'w'), indent=1)
