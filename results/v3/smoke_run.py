import json,sys,time
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2]))
from hotpot_loader import load_hotpot, sample_examples
from llm_client import LocalLlama
from meko_client import MekoClient
from arm_b import run_arm_b
import run_benchmark as rb
ids=sys.argv[1].split(',')
data=load_hotpot('data/hotpot_sample50.json'); batch=[e for e in sample_examples(data,n=50,seed=0) if e['_id'][:8] in ids]
llm=LocalLlama(); llm.default_seed=0
m=MekoClient(); m.initialize(); dp=json.load(open('results/datapack.json'))['datapack_id']
out=open('results/v3/smoke/arm_b.jsonl','a')
for ex in batch:
    r=run_arm_b(ex,llm,m,dp); r['metrics']=rb._row_metrics(ex,r['pred'])
    out.write(json.dumps(r,ensure_ascii=False)+'\n'); out.flush()
    print(ex['_id'][:8],'gold=',ex['answer'],'pred=',r['pred']['answer'],r['metrics'],'tok',r['total_tokens'],'hop',r['texts']['hop_titles'],flush=True)
