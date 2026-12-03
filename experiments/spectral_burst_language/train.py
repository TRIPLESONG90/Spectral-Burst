import argparse,json,random,time
from dataclasses import asdict
from pathlib import Path
import torch
import torch.nn.functional as F
from data import CharTokenizer,BlockDataset
from model import BurstLanguageModel,Config

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--text',type=Path,default=Path(__file__).with_name('sample_corpus.txt'))
    p.add_argument('--out',type=Path,default=Path('spectral_language.pt'))
    p.add_argument('--steps',type=int,default=1500)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--context',type=int,default=48)
    p.add_argument('--block',type=int,default=12)
    p.add_argument('--dim',type=int,default=64)
    p.add_argument('--depth',type=int,default=3)
    p.add_argument('--refine',type=int,default=3)
    p.add_argument('--lr',type=float,default=0.002)
    p.add_argument('--seed',type=int,default=17)
    p.add_argument('--device',default='auto')
    a=p.parse_args()
    torch.manual_seed(a.seed);random.seed(a.seed)
    device=('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
    text=a.text.read_text(encoding='utf-8')
    # Character-vocab derived only from training text. Sample corpus is a tiny demo.
    tok=CharTokenizer(text=text)
    cfg=Config(vocab_size=tok.size,context=a.context,block=a.block,dim=a.dim,depth=a.depth,refine=a.refine)
    ds=BlockDataset(text,tok,cfg.context,cfg.block)
    model=BurstLanguageModel(cfg).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr)
    print(json.dumps({'device':device,'characters':len(text),'vocab':tok.size,'params':sum(q.numel() for q in model.parameters())}),flush=True)
    model.train();start=time.time()
    for s in range(1,a.steps+1):
        x,y=ds.sample(a.batch,device)
        predictions=model(x,return_all=True)
        # All future-token positions are predicted simultaneously, not teacher-forced.
        # Deep supervision makes intermediate iterations usable as burst exits.
        loss=sum(F.cross_entropy(z.reshape(-1,cfg.vocab_size),y.reshape(-1)) for z in predictions)/len(predictions)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step()
        if s==1 or s%max(1,a.steps//5)==0 or s==a.steps:
            print(json.dumps({'step':s,'loss':round(loss.item(),4),'seconds':round(time.time()-start,1)}),flush=True)
    model.eval()
    x,y=ds.sample(32,device)
    with torch.no_grad():
        predictions=model(x).argmax(-1)
        acc=(predictions==y).float().mean().item()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'config':asdict(cfg),'chars':tok.chars,'model':model.state_dict(),'steps':a.steps,'training_sample_token_accuracy':acc,'train_file':str(a.text)},a.out)
    print(json.dumps({'saved':str(a.out),'training_sample_token_accuracy':round(acc,4)}),flush=True)

if __name__=='__main__':main()
