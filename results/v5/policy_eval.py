"""v5 offline policy study (no new Meko calls). For every one of the 50 questions we have
cached: Meko-B answer+tokens (v4 seed0), full-context single-call 'direct' answer+tokens
(v4 probe + v4 fallbacks + v5 fill), and 3-agent A (v3 seed0). Decoding is greedy
(temperature 0), so seed0 == seed1 == seed2 for these arms (v4 CI widths are 0).
We score fallback rules = subsets of the 5 label-free signals, and pick a rule with
leave-one-question-out CV so the reported number is not tuned on the question it scores."""
import itertools, json, sys
R = [json.loads(l) for l in open('results/v4/seed0/arm_bprime.jsonl')]
A = {r['id']: r for r in map(json.loads, open('results/v3/seed0/arm_a.jsonl'))}
D = {}
for f in ('results/v4/probe/probe_seed0.jsonl', 'results/v5/direct_fill.jsonl'):
    for l in open(f):
        r = json.loads(l); D[r['id']] = r['direct']
for r in R:  # v4 fallback rows already ran the direct answerer
    if r['fallback']:
        tok = sum(u['total_tokens'] for u in r['usages'] if u['agent'] == 'answerer_fallback')
        D.setdefault(r['id'], {'f1': r['metrics']['f1'], 'em': r['metrics']['em'], 'tok': tok, 'from': 'v4fb'})
rows = [r for r in R if r['id'] in D]
print('questions with all arms:', len(rows), '/', len(R))
SIG = ['thin_evidence', 'two_entity_q', 'ans_not_in_ev', 'empty_answer', 'ans_in_question']
def score(rs, rule):
    f1 = em = tok = fb = 0
    for r in rs:
        go = any(r['signals'][s] for s in rule)
        d = D[r['id']]
        if go: f1 += d['f1']; em += d['em']; tok += r['b_total_tokens'] + d['tok']; fb += 1
        else: f1 += r['b_metrics']['f1']; em += r['b_metrics']['em']; tok += r['b_total_tokens']
    n = len(rs); return dict(f1=100*f1/n, em=100*em/n, tok=tok/n, fb=100*fb/n)
n = len(rows)
a_f1 = 100*sum(A[r['id']]['metrics']['f1'] for r in rows)/n; a_em = 100*sum(A[r['id']]['metrics']['em'] for r in rows)/n
a_tok = sum(A[r['id']]['total_tokens'] for r in rows)/n
d_f1 = 100*sum(D[r['id']]['f1'] for r in rows)/n; d_em = 100*sum(D[r['id']]['em'] for r in rows)/n
d_tok = sum(D[r['id']]['tok'] for r in rows)/n
b = score(rows, [])
out = {'n': n, 'A': dict(f1=a_f1, em=a_em, tok=a_tok), 'B_only': b,
       'direct_full_ctx_1call': dict(f1=d_f1, em=d_em, tok=d_tok), 'rules': {}}
rules = [c for k in range(1, 6) for c in itertools.combinations(SIG, k)]
for c in rules: out['rules']['+'.join(c)] = score(rows, c)
v4 = score(rows, SIG); out['v4_rule_all5'] = v4
# objective: max F1 subject to tokens <= 0.55*A (keep >=45% saving); tie -> fewer tokens
def pick(rs):
    best = None
    for c in rules:
        s = score(rs, c)
        if s['tok'] > 0.55 * a_tok: continue
        key = (round(s['f1'], 6), -s['tok'])
        if best is None or key > best[0]: best = (key, c)
    return best[1]
full_pick = pick(rows); out['picked_on_all50'] = {'rule': full_pick, **score(rows, full_pick)}
f1 = em = tok = fb = 0; picks = {}
for i, r in enumerate(rows):
    c = pick(rows[:i] + rows[i+1:]); picks['+'.join(c)] = picks.get('+'.join(c), 0) + 1
    s = score([r], c); f1 += s['f1']; em += s['em']; tok += s['tok']; fb += s['fb']
out['loocv'] = dict(f1=f1/n, em=em/n, tok=tok/n, fb=fb/n, rules_chosen=picks)
json.dump(out, open('results/v5/policy_eval.json', 'w'), indent=1)
def line(name, s): print(f"{name:42s} EM {s['em']:5.1f} F1 {s['f1']:5.1f} tok {s['tok']:7.1f} save {100*(1-s['tok']/a_tok):5.1f}%" + (f" fb {s['fb']:.0f}%" if 'fb' in s else ''))
line('A 3-agent full ctx', out['A']); line('B Meko only', b); line("v4 B' (all 5 signals)", v4)
line('direct full ctx, 1 call (no Meko)', out['direct_full_ctx_1call'])
line('best rule on all 50 (optimistic)', out['picked_on_all50']); print('  rule:', full_pick)
line('LOOCV-selected rule (honest)', out['loocv']); print('  chosen:', picks)
for k, s in sorted(out['rules'].items(), key=lambda kv: -kv[1]['f1'])[:8]: line(k[:42], s)
