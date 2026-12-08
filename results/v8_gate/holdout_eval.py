"""One-shot holdout evaluation of the frozen v8 gate (GATE_FROZEN: fallback iff ans_minp < 0.6)
on the 30 v7 questions. C answer/tokens from the logprob re-run (lp_holdout.jsonl); D reused from v6;
C' (v7, v4 signals) from ctxsearch.jsonl. Paired bootstrap 10k, seed 0."""
import json, os, random
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
TAU = 0.6
R = [json.loads(l) for l in open('results/v7_ctxsearch/ctxsearch.jsonl')]
L = {r['id']: r for r in map(json.loads, open('results/v8_gate/lp_holdout.jsonl'))}
assert len(L) == len(R) == 30
n = len(R)
def arm(f): return [f(r) for r in R]  # (em, f1, tok, fb)
C2 = arm(lambda r: (r['D']['em'], r['D']['f1'], L[r['id']]['tok'] + r['D']['tok'], 1) if L[r['id']]['ans_minp'] < TAU
         else (L[r['id']]['em'], L[r['id']]['f1'], L[r['id']]['tok'], 0))
Cp = arm(lambda r: (r['D']['em'], r['D']['f1'], r['C']['tok'] + r['D']['tok'], 1) if r['fallback'] else (r['C']['em'], r['C']['f1'], r['C']['tok'], 0))
D = arm(lambda r: (r['D']['em'], r['D']['f1'], r['D']['tok'], 0))
C = arm(lambda r: (L[r['id']]['em'], L[r['id']]['f1'], L[r['id']]['tok'], 0))
def s(v): return {'em': 100*sum(x[0] for x in v)/n, 'f1': 100*sum(x[1] for x in v)/n, 'tok': sum(x[2] for x in v)/n, 'fb': 100*sum(x[3] for x in v)/n}
res = {'n': n, 'tau': TAU, 'arms': {"C'' (v8 gate)": s(C2), "C' (v7, v4 signals)": s(Cp), 'D (full context, v6)': s(D), 'C (logprob re-run)': s(C)},
       'rerun_answer_identical_to_v7_C': sum(L[r['id']]['same_as_logged'] for r in R)}
dt = res['arms']['D (full context, v6)']['tok']
for k in res['arms']: res['arms'][k]['saving_vs_D_pct'] = 100*(1 - res['arms'][k]['tok']/dt)
good = [L[r['id']]['ans_minp'] for r in R if L[r['id']]['f1'] >= 0.5]; bad = [L[r['id']]['ans_minp'] for r in R if L[r['id']]['f1'] < 0.5]
res['auc_minp_good_vs_bad'] = sum((a > b) + 0.5*(a == b) for a in good for b in bad)/(len(good)*len(bad)) if good and bad else None
fb = [r for r in R if L[r['id']]['ans_minp'] < TAU]; kp = [r for r in R if L[r['id']]['ans_minp'] >= TAU]
res['on_fallback'] = {'n': len(fb), 'C_f1': 100*sum(L[r['id']]['f1'] for r in fb)/max(1, len(fb)), 'D_f1': 100*sum(r['D']['f1'] for r in fb)/max(1, len(fb))}
res['on_kept'] = {'n': len(kp), 'C_f1': 100*sum(L[r['id']]['f1'] for r in kp)/max(1, len(kp)), 'D_f1': 100*sum(r['D']['f1'] for r in kp)/max(1, len(kp))}
rng = random.Random(0); res['paired_bootstrap_f1'] = {}
for name, X, Y in (("C''-D", C2, D), ("C''-C'(v7)", C2, Cp)):
    d = [a[1] - b[1] for a, b in zip(X, Y)]; m = sum(d)/n
    bs = sorted(sum(rng.choice(d) for _ in d)/n for _ in range(10000))
    res['paired_bootstrap_f1'][name] = {'mean': 100*m, 'ci95': [100*bs[250], 100*bs[9749]], 'wins': sum(x > 0 for x in d), 'losses': sum(x < 0 for x in d), 'ties': sum(x == 0 for x in d)}
json.dump(res, open('results/v8_gate/holdout.json', 'w'), indent=1)
for k, v in res.items(): print(k, v)
