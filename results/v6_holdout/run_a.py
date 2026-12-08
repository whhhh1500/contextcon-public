"""v6 holdout Arm A (3-agent full context, no Meko; run_arm_a unchanged), same questions/order, resumable."""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from arm_a import run_arm_a
from llm_client import LocalLlama
from run_benchmark import _row_metrics
batch = json.load(open('results/v6_holdout/holdout_sample.json'))
out = 'results/v6_holdout/arm_a.jsonl'
done = {json.loads(l)['id'] for l in open(out)} if os.path.exists(out) else set()
llm = LocalLlama(n_threads=4); llm.default_seed = 0
for ex in batch:
    if ex['_id'] in done: continue
    row = run_arm_a(ex, llm); row['metrics'] = _row_metrics(ex, row['pred'])
    with open(out, 'a') as f: f.write(json.dumps({k: row[k] for k in ('id', 'pred', 'metrics', 'total_tokens', 'input_tokens', 'output_tokens', 'wall_s')}, ensure_ascii=False) + '\n')
    done.add(ex['_id']); print(len(done), ex['_id'], row['metrics']['f1'], row['total_tokens'], f"{row['wall_s']:.0f}s", flush=True)
