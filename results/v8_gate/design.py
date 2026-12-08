"""v8 gate design on the v5 50 questions ONLY (no holdout data is read here).
Signal: ans_minp = min token probability over the answer-value tokens of C's JSON output
(local Qwen2.5-1.5B, greedy, same prompt/evidence as v5 C).
Pre-declared search space (kept tiny on purpose; v5's 31-subset search overfit):
  R1: fallback to D iff ans_minp < tau
  R2: fallback to D iff ans_minp < tau OR empty_answer (v4 signal)
  tau grid: 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95
Selection: max mean design F1(C''), ties -> fewer tokens/q, then simpler rule (R1).
Honesty check: leave-one-out over the 50 (select on 49, apply to the held-out 1)."""
import json, math, os, random, sys
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, '.')
from arm_bprime import compute_signals, SIGNALS
R = [json.loads(l) for l in open('results/v4/seed0/arm_bprime.jsonl')]
Q = {r['id']: r['question'] for r in R}
C5 = {r['id']: r for r in map(json.loads, open('results/v5/arm_c.jsonl'))}
L = {r['id']: r for r in map(json.loads, open('results/v8_gate/lp_design.jsonl'))}
D = {}
for f in ('results/v4/probe/probe_seed0.jsonl', 'results/v5/direct_fill.jsonl'):
    for l in open(f): r = json.loads(l); D[r['id']] = r['direct']
for r in R:
    if r['fallback'] and r['id'] not in D:
        D[r['id']] = {'f1': r['metrics']['f1'], 'em': r['metrics']['em'], 'tok': sum(u['total_tokens'] for u in r['usages'] if u['agent'] == 'answerer_fallback')}
ids = [r['id'] for r in R]; n = len(ids)
assert all(i in L for i in ids), 'design logprob run incomplete'
same = sum(L[i]['same_as_logged'] for i in ids)
SIG = {i: compute_signals(Q[i], C5[i]['answer'], C5[i]['evidence'], C5[i]['sent_n'] or 0) for i in ids}
TAUS = [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95]
RULES = {'R1': lambda i, t: L[i]['ans_minp'] < t, 'R2': lambda i, t: L[i]['ans_minp'] < t or SIG[i]['empty_answer']}
def v4(i, t=None): return any(SIG[i][k] for k in SIGNALS)
def score(rule, t, sub):
    f = e = tok = fb = 0
    for i in sub:
        go = rule(i, t); c = C5[i]
        f += D[i]['f1'] if go else c['f1']; e += D[i]['em'] if go else c['em']
        tok += c['tok'] + (D[i]['tok'] if go else 0); fb += go
    m = len(sub); return {'f1': 100*f/m, 'em': 100*e/m, 'tok': tok/m, 'fb': 100*fb/m}
def select(sub):
    best = None
    for rn in ('R1', 'R2'):
        for t in TAUS:
            s = score(RULES[rn], t, sub); key = (round(s['f1'], 9), -s['tok'], rn == 'R1')
            if best is None or key > best[0]: best = (key, rn, t, s)
    return best[1], best[2], best[3]
rn, tau, s = select(ids)
grid = {f'{r}@{t}': score(RULES[r], t, ids) for r in RULES for t in TAUS}
loo = [];
for j in ids:
    r2, t2, _ = select([i for i in ids if i != j]); go = RULES[r2](j, t2)
    loo.append((D[j]['f1'] if go else C5[j]['f1'], D[j]['em'] if go else C5[j]['em'], C5[j]['tok'] + (D[j]['tok'] if go else 0), go, f'{r2}@{t2}'))
good = [i for i in ids if C5[i]['f1'] >= 0.5]; bad = [i for i in ids if C5[i]['f1'] < 0.5]
def auc(xs_good, xs_bad):  # P(conf_good > conf_bad)
    return sum((a > b) + 0.5*(a == b) for a in xs_good for b in xs_bad) / (len(xs_good)*len(xs_bad))
res = {'n': n, 'logprob_rerun_answer_identical': same,
       'selected': {'rule': rn, 'tau': tau, **s},
       'D': score(lambda i, t: True, None, ids) if False else {'f1': 100*sum(D[i]['f1'] for i in ids)/n, 'em': 100*sum(D[i]['em'] for i in ids)/n, 'tok': sum(D[i]['tok'] for i in ids)/n},
       'C': {'f1': 100*sum(C5[i]['f1'] for i in ids)/n, 'em': 100*sum(C5[i]['em'] for i in ids)/n, 'tok': sum(C5[i]['tok'] for i in ids)/n},
       "C'_v4": score(v4, None, ids), 'grid': grid,
       'loo': {'f1': 100*sum(x[0] for x in loo)/n, 'em': 100*sum(x[1] for x in loo)/n, 'tok': sum(x[2] for x in loo)/n, 'fb': 100*sum(x[3] for x in loo)/n,
               'chosen': {k: [x[4] for x in loo].count(k) for k in set(x[4] for x in loo)}},
       'auc_minp_good_vs_bad': auc([L[i]['ans_minp'] for i in good], [L[i]['ans_minp'] for i in bad]),
       'auc_v4_not_fired': auc([0 if v4(i) else 1 for i in good], [0 if v4(i) else 1 for i in bad]),
       'n_good_bad': [len(good), len(bad)]}
json.dump(res, open('results/v8_gate/design.json', 'w'), indent=1)
for k, v in res.items():
    if k != 'grid': print(k, v)
for k, v in grid.items(): print(' ', k, {a: round(b, 1) for a, b in v.items()})
