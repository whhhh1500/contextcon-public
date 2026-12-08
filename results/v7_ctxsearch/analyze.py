"""Score v7 (context_search-only) C, C' and reused v6 D on the 30 holdout questions; paired bootstrap 10k seed 0."""
import json, os, random
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
R = [json.loads(l) for l in open('results/v7_ctxsearch/ctxsearch.jsonl')]
V6 = {r['id']: r for r in map(json.loads, open('results/v6_holdout/holdout.jsonl'))}
n = len(R)
def cp(r, k): return r['D'][k] if r['fallback'] else r['C'][k]
arms = {
 'D: 1 call, full context (no Meko; reused v6)': [(r['D']['em'], r['D']['f1'], r['D']['tok'], r['D']['tok']) for r in R],
 'C: 1 call, context_search evidence only': [(r['C']['em'], r['C']['f1'], r['C']['tok'], r['C']['tok'] + r['planner_tok']) for r in R],
 "C': C + v4 signals -> D": [(cp(r, 'em'), cp(r, 'f1'), r['C']['tok'] + (r['D']['tok'] if r['fallback'] else 0),
                              r['C']['tok'] + r['planner_tok'] + (r['D']['tok'] if r['fallback'] else 0)) for r in R]}
res = {'n': n, 'seed': 20261129, 'arms': {}}
for k, v in arms.items():
    res['arms'][k] = {'em': 100*sum(x[0] for x in v)/n, 'f1': 100*sum(x[1] for x in v)/n,
                      'tok_excl_planner': sum(x[2] for x in v)/n, 'tok_incl_planner': sum(x[3] for x in v)/n}
calls = [r['meko_calls'] for r in R]
res['meko_calls'] = {'total': sum(calls), 'per_q_mean': sum(calls)/n, 'hist': {str(c): calls.count(c) for c in sorted(set(calls))}}
hits = [x['kb_hits'] for r in R for x in r['meko_log']]
res['kb_hits_per_call'] = {'mean': sum(hits)/len(hits), 'zero_hit_calls': sum(h == 0 for h in hits), 'calls': len(hits)}
sn = sorted(r['sent_n'] for r in R); res['sent_n'] = {'median': sn[n//2], 'zero': sum(s == 0 for s in sn),
    'v6_median': sorted(V6[r['id']]['sent_n'] for r in R)[n//2], 'v6_zero': sum(V6[r['id']]['sent_n'] == 0 for r in R)}
res['fallback_rate'] = 100*sum(r['fallback'] for r in R)/n
sig = {}
for r in R:
    for s in r['fired']: sig[s] = sig.get(s, 0) + 1
res['signal_counts'] = sig
fb = [r for r in R if r['fallback']]; nf = [r for r in R if not r['fallback']]
res['on_fallback_qs'] = {'n': len(fb), 'C_f1': 100*sum(r['C']['f1'] for r in fb)/max(1, len(fb)), 'D_f1': 100*sum(r['D']['f1'] for r in fb)/max(1, len(fb))}
res['on_kept_qs'] = {'n': len(nf), 'C_f1': 100*sum(r['C']['f1'] for r in nf)/max(1, len(nf)), 'D_f1': 100*sum(r['D']['f1'] for r in nf)/max(1, len(nf))}
rng = random.Random(0); boot = {}
for name, fn in (("C'-D", lambda r: cp(r, 'f1') - r['D']['f1']), ("C-D", lambda r: r['C']['f1'] - r['D']['f1']),
                 ("C(v7)-C(v6)", lambda r: r['C']['f1'] - V6[r['id']]['C']['f1'])):
    d = [fn(r) for r in R]; m = sum(d)/n
    bs = sorted(sum(rng.choice(d) for _ in d)/n for _ in range(10000))
    boot[name] = {'mean': 100*m, 'ci95': [100*bs[250], 100*bs[9749]], 'wins': sum(x > 0 for x in d), 'losses': sum(x < 0 for x in d), 'ties': sum(x == 0 for x in d), 'n': n}
res['paired_bootstrap_f1'] = boot
json.dump(res, open('results/v7_ctxsearch/summary.json', 'w'), indent=1)
dt = res['arms']['D: 1 call, full context (no Meko; reused v6)']['tok_excl_planner']
for k, s in res['arms'].items():
    print(f"{k:46s} EM {s['em']:5.1f} F1 {s['f1']:5.1f} tok {s['tok_excl_planner']:6.0f} (incl planner {s['tok_incl_planner']:6.0f}) saving vs D {100*(1-s['tok_excl_planner']/dt):5.1f}%")
for k in ('meko_calls', 'kb_hits_per_call', 'sent_n', 'fallback_rate', 'signal_counts', 'on_fallback_qs', 'on_kept_qs'): print(k, res[k])
for k, v in boot.items(): print(k, v)
