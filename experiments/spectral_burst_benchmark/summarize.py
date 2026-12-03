from pathlib import Path
import json,statistics
p=Path(__file__).parent
recs=[json.loads((q/'results.json').read_text()) for q in [p,p/'seed_43',p/'seed_44']]
fields=['parameters','train_wall_seconds','inference_batch_1_ms','inference_batch_16_ms']
fieldsval=['ppl','token_accuracy','block_accuracy']
res={}
for name in ['spectral_burst','transformer_block']:
    a=[r['models'][name] for r in recs]
    res[name]={f:{'mean':statistics.mean(v[f] for v in a),'min':min(v[f] for v in a),'max':max(v[f] for v in a)} for f in fields}
    res[name].update({'val_'+f:{'mean':statistics.mean(v['validation'][f] for v in a),'min':min(v['validation'][f] for v in a),'max':max(v['validation'][f] for v in a)} for f in fieldsval})
(p/'summary.json').write_text(json.dumps(res,indent=2),encoding='utf-8')
print(json.dumps(res,indent=2))
