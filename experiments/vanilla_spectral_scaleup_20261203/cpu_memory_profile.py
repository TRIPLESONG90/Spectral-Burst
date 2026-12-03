"""Run each model in a fresh subprocess for OS peak RSS measurement (Linux, KiB)."""
import argparse,json,resource,torch
from scaleup import get_models
p=argparse.ArgumentParser();p.add_argument('--model',choices=['spectral','transformer'],required=True);p.add_argument('--context',type=int,default=512);p.add_argument('--width',type=int,default=128);p.add_argument('--depth',type=int,default=3);p.add_argument('--batch',type=int,default=1);a=p.parse_args()
torch.set_num_threads(4)
a1,b1,w=get_models(90,a.context,8,a.width,a.depth,2);m=a1 if a.model=='spectral' else b1
del a1,b1
x=torch.randint(0,90,(a.batch,a.context))
with torch.inference_mode():
 for _ in range(8):m(x)
print(json.dumps({'model':a.model,'context':a.context,'width':a.width,'depth':a.depth,'model_params':sum(p.numel() for p in m.parameters()),'peak_process_rss_mib':round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2),'note':'Peak of entire process, not pure model tensor memory; measured in separate interpreter'}))
