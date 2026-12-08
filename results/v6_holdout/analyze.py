"""Score v6 holdout: C, D, C' (unchanged v4 signals -> D), paired bootstrap 10k (seed 0) of C'-D (and C-D)."""
import json, random, os
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
R = [json.loads(l) for l in open('results/v6_holdout/holdout.jsonl')]
A = {}
if os.path.exists('results/v6_holdout/arm_a.jsonl'):
    A = {r['id']: r for r in map(json.loads, open('results/v6_holdout/arm_a.jsonl'))}
n = len(R)
def cp(r, k): return r['D'][k] if r['fallback'] else r['C'][k]
arms = {
 'D: 1 call, full context (no Meko)': [(r['D']['em'], r['D']['f1'], r['D']['tok'], r['D']['tok']) for r in R],
 'C: 1 call, Meko evidence only': [(r['C']['em'], r['C']['f1'], r['C']['tok'], r['C']['tok'] + r['planner_tok']) for r in R],
 "C': C + v4 signals -> D": [(cp(r,'em'), cp(r,'f1'), r['C']['tok'] + (r['D']['tok'] if r['fallback'] else 0),
                              r['C']['tok'] + r['planner_tok'] + (r['D']['tok'] if r['fallback'] else 0)) for r in R]}
res = {'n': n, 'seed': 20261129, 'arms': {}}
for k, v in arms.items():
    res['arms'][k] = {'em': 100*sum(x[0] for x in v)/n, 'f1': 100*sum(x[1] for x in v)/n,
                      'tok_v5_style': sum(x[2] for x in v)/n, 'tok_incl_planner': sum(x[3] for x in v)/n}
res['fallback_rate'] = 100*sum(r['fallback'] for r in R)/n
sig = {}
for r in R:
    for s in r['fired']: sig[s] = sig.get(s, 0) + 1
res['signal_counts'] = sig
res['meko_error_questions'] = sum(bool(r['meko_errors']) for r in R)
fb = [r for r in R if r['fallback']]; nf = [r for r in R if not r['fallback']]
res['on_fallback_qs'] = {'n': len(fb), 'C_f1': 100*sum(r['C']['f1'] for r in fb)/max(1,len(fb)), 'D_f1': 100*sum(r['D']['f1'] for r in fb)/max(1,len(fb))}
res['on_kept_qs'] = {'n': len(nf), 'C_f1': 100*sum(r['C']['f1'] for r in nf)/max(1,len(nf)), 'D_f1': 100*sum(r['D']['f1'] for r in nf)/max(1,len(nf))}
rng = random.Random(0); boot = {}
pairs = [("C'-D", lambda r: cp(r,'f1') - r['D']['f1']), ("C-D", lambda r: r['C']['f1'] - r['D']['f1'])]
RA = [r for r in R if r['id'] in A]
if RA:
    res['A_subset'] = {'n': len(RA), 'A_em': 100*sum(A[r['id']]['metrics']['em'] for r in RA)/len(RA),
        'A_f1': 100*sum(A[r['id']]['metrics']['f1'] for r in RA)/len(RA), 'A_tok': sum(A[r['id']]['total_tokens'] for r in RA)/len(RA),
        'Cp_f1': 100*sum(cp(r,'f1') for r in RA)/len(RA), 'Cp_em': 100*sum(cp(r,'em') for r in RA)/len(RA),
        'D_f1': 100*sum(r['D']['f1'] for r in RA)/len(RA), 'D_em': 100*sum(r['D']['em'] for r in RA)/len(RA)}
    print('A subset', res['A_subset'])
for name, fn in pairs + ([("C'-A (A subset)", lambda r: cp(r,'f1') - A[r['id']]['metrics']['f1'])] if RA else []):
    S = RA if 'A' in name.split('-')[1] else R
    d = [fn(r) for r in S]; m = sum(d)/len(S)
    bs = sorted(sum(rng.choice(d) for _ in d)/len(d) for _ in range(10000))
    boot[name] = {'mean': 100*m, 'ci95': [100*bs[250], 100*bs[9749]], 'wins': sum(x > 0 for x in d), 'losses': sum(x < 0 for x in d), 'ties': sum(x == 0 for x in d), 'n': len(d)}
res['paired_bootstrap_f1'] = boot
json.dump(res, open('results/v6_holdout/summary.json', 'w'), indent=1)
dt = res['arms']['D: 1 call, full context (no Meko)']['tok_v5_style']
for k, s in res['arms'].items():
    print(f"{k:36s} EM {s['em']:5.1f} F1 {s['f1']:5.1f} tok {s['tok_v5_style']:6.0f} (+planner {s['tok_incl_planner']:6.0f}) vs D {100*(1-s['tok_v5_style']/dt):5.1f}% / {100*(1-s['tok_incl_planner']/dt):5.1f}%")
print('n', n, 'fallback', res['fallback_rate'], sig, 'meko_err_q', res['meko_error_questions'])
print('fb qs', res['on_fallback_qs'], 'kept', res['on_kept_qs'])
for k, v in boot.items(): print(k, v)
