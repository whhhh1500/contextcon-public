"""v8: re-run ONLY the local C answerer call (same prompt, same evidence, temperature 0, seed 0)
with token logprobs, to get an answer-confidence signal. No Meko calls: evidence is read from logs.
  design : 50 v5 questions, evidence from results/v5/arm_c.jsonl
  holdout: 30 v6/v7 questions, evidence from results/v7_ctxsearch/ctxsearch.jsonl (run only after the gate is frozen)
Usage: python run_lp.py design|holdout   (resumable)"""
import json, math, os, re, sys, time
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, '.')
from llama_cpp import Llama
from prompts import ANSWERER_SYS_B
from answer_parse import parse_answer
from hotpot_eval import f1_score, exact_match_score

which = sys.argv[1]
if which == 'design':
    data = {e['_id']: e for e in json.load(open('data/hotpot_sample50.json'))}
    rows = [(r['id'], r['evidence'], r) for r in map(json.loads, open('results/v5/arm_c.jsonl'))]
else:
    assert which == 'holdout'
    assert os.path.exists('results/v8_gate/GATE_FROZEN'), 'freeze the gate first'
    rows = [(r['id'], r['evidence'], r) for r in map(json.loads, open('results/v7_ctxsearch/ctxsearch.jsonl'))]
    data = {e['_id']: e for e in json.load(open('results/v6_holdout/holdout_sample.json'))}
out = f'results/v8_gate/lp_{which}.jsonl'
done = {json.loads(l)['id'] for l in open(out)} if os.path.exists(out) else set()
llm = Llama(model_path='models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf', n_ctx=8192, n_threads=4, n_gpu_layers=0, verbose=False, logits_all=True)

def answer_span_lps(lp):
    toks = [x['token'] for x in lp]; text = ''.join(toks)
    m = re.search(r'"answer"\s*:\s*"', text)
    if not m: return text, []
    s = m.end(); e = s
    while e < len(text) and not (text[e] == '"' and text[e-1] != '\\'): e += 1
    res, pos = [], 0
    for x in lp:
        a, b = pos, pos + len(x['token']); pos = b
        if b > s and a < e: res.append(float(x['logprob']))
    return text, res

for qid, ev, prev in rows:
    if qid in done: continue
    ex = data[qid]; t0 = time.time()
    o = llm.create_chat_completion(messages=[{'role': 'system', 'content': ANSWERER_SYS_B}, {'role': 'user', 'content':
        f"Evidence:\n{ev}\n\nQuestion: {ex['question']}\n\nReturn JSON with the final answer and supporting facts."}],
        temperature=0.0, max_tokens=256, seed=0, logprobs=True, top_logprobs=1)
    ch = o['choices'][0]; txt = (ch['message']['content'] or '').strip()
    a = parse_answer(txt, ex)['answer']
    _, alp = answer_span_lps(ch['logprobs']['content'])
    prev_a = prev['answer'] if which == 'design' else prev['C']['answer']
    rec = {'id': qid, 'answer': a, 'same_as_logged': a == prev_a, 'em': exact_match_score(a, ex['answer']), 'f1': f1_score(a, ex['answer']),
           'tok': o['usage']['total_tokens'], 'ans_lp': alp,
           'ans_minp': math.exp(min(alp)) if alp else 0.0, 'ans_meanlp': sum(alp)/len(alp) if alp else -99.0, 'wall_s': time.time() - t0}
    open(out, 'a').write(json.dumps(rec) + '\n'); done.add(qid)
    print(len(done), qid, repr(a), 'same', rec['same_as_logged'], 'minp', round(rec['ans_minp'], 3), 'f1', round(rec['f1'], 2), flush=True)
