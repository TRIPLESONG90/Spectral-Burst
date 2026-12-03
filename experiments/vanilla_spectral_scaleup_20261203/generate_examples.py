"""Generate 8-char blocks from saved trained conditional block model; demonstrative, not a general LLM."""
import argparse,json,torch
from pathlib import Path
from spectral_model import Config,BurstLanguageModel
from baseline_ref import CrossBlockTransformer
from scaleup import corpus
p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--seed',type=int,default=42);p.add_argument('--blocks',type=int,default=5);p.add_argument('--offset',type=int,default=250);a=p.parse_args()
d=torch.load(a.checkpoint,map_location='cpu',weights_only=False);v=d['vocab'];stoi={s:i for i,s in enumerate(v)}
if d['model']=='spectral':m=BurstLanguageModel(Config(len(v),d['context'],d['block'],d['dim'],d['depth'],d['refine']))
else:m=CrossBlockTransformer(len(v),d['context'],d['block'],d['dim'],d['depth'])
m.load_state_dict(d['state_dict']);m.eval();torch.set_num_threads(4)
raw=corpus(a.seed+733,lines=2000);offset=a.offset;ctx=d['context'];block=d['block']
text=raw[offset:offset+ctx]
assert len(text)==ctx and all(c in stoi for c in text)
initial=text
with torch.inference_mode():
 for _ in range(a.blocks):
  x=torch.tensor([[stoi[c] for c in text]],dtype=torch.long)
  predicted=m(x).argmax(-1)[0].tolist()
  out=''.join(v[i] for i in predicted)
  text=(text+out)[-ctx:]
print(json.dumps({'model':d['model'],'context':ctx,'input_tail':initial[-90:],'generated':text[-a.blocks*block:],'true_next':raw[offset+ctx:offset+ctx+a.blocks*block],'note':'Generated blocks have no intra-block causal conditioning. Errors accumulate.'},ensure_ascii=False,indent=2))
