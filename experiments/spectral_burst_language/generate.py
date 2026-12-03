"""Generate text in fixed-size burst blocks, using a trained checkpoint."""
import argparse
import torch
from model import BurstLanguageModel,Config
from data import CharTokenizer

def generate(model,tok,prompt,blocks=3,threshold=.8,device='cpu'):
    context=model.cfg.context
    # Prefix left-padded; model was trained mostly on full contexts.
    ids=tok.encode(prompt)
    if len(ids)<context:ids=[0]*(context-len(ids))+ids
    results=[]
    for _ in range(blocks):
        x=torch.tensor([ids[-context:]],dtype=torch.long,device=device)
        out,steps,conf=model.burst(x,threshold=threshold)
        block=out[0].tolist()
        ids.extend(block)
        results.append({'text':tok.decode(block),'internal_steps':steps,'min_confidence':round(float(conf.min()),3)})
    return results

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',default='spectral_language.pt')
    p.add_argument('--prompt',required=True)
    p.add_argument('--blocks',type=int,default=3)
    p.add_argument('--threshold',type=float,default=.8)
    p.add_argument('--device',default='auto')
    a=p.parse_args()
    device=('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
    ck=torch.load(a.checkpoint,map_location=device,weights_only=True)
    tok=CharTokenizer(chars=ck['chars'])
    model=BurstLanguageModel(Config(**ck['config'])).to(device)
    model.load_state_dict(ck['model']);model.eval()
    blocks=generate(model,tok,a.prompt,a.blocks,a.threshold,device)
    print('Prompt:',a.prompt)
    for i,b in enumerate(blocks,1):print('Burst',i,repr(b['text']),'internal_steps',b['internal_steps'],'min_confidence',b['min_confidence'])
    print('Generated:',a.prompt+''.join(x['text'] for x in blocks))

if __name__=='__main__':main()
