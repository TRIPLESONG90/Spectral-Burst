"""Train fixed-length parallel next-character block models on user's UTF-8 text.
A research task, NOT standard next-token autoregressive pretraining.
Validation uses a held-out contiguous tail; overlapping windows stay within split.
"""
import argparse,json,math,random,time
from pathlib import Path
import torch
from torch.nn import functional as F
from spectral_model import Config,BurstLanguageModel
from bench import CrossBlockTransformer,eval_model

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--text',type=Path,required=True);p.add_argument('--context',type=int,default=512)
    p.add_argument('--block',type=int,default=8);p.add_argument('--dim',type=int,default=64)
    p.add_argument('--depth',type=int,default=2);p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--batch',type=int,default=16);p.add_argument('--lr',type=float,default=0.001)
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--output',type=Path,default=Path('runs/text'))
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    raw=args.text.read_text(encoding='utf-8')
    chars=sorted(set(raw));stoi={c:i for i,c in enumerate(chars)}
    ids=torch.tensor([stoi[c] for c in raw],dtype=torch.long)
    cut=int(len(ids)*0.9); train=ids[:cut]; val=ids[cut:]
    assert min(len(train),len(val))>args.context+args.block+1,'Need enough text for separate train/validation windows'
    dev=torch.device('cuda' if args.device=='auto' and torch.cuda.is_available() else ('cpu' if args.device=='auto' else args.device))
    if dev.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('No CUDA GPU')
    torch.manual_seed(42); out=[]
    def samples(seq,batch):
        i=torch.randint(0,len(seq)-args.context-args.block,(batch,))
        positions=i[:,None]+torch.arange(args.context+args.block)[None]
        z=seq[positions]
        return z[:,:args.context].to(dev),z[:,args.context:].to(dev)
    for name,model in [('spectral',BurstLanguageModel(Config(len(chars),args.context,args.block,args.dim,args.depth,2))),('transformer',CrossBlockTransformer(len(chars),args.context,args.block,args.dim,args.depth))]:
        model=model.to(dev); opt=torch.optim.AdamW(model.parameters(),lr=args.lr)
        start=time.perf_counter();model.train()
        for step in range(args.steps):
            x,y=samples(train,args.batch); logit=model(x)
            loss=F.cross_entropy(logit.reshape(-1,len(chars)),y.reshape(-1))
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            if (step+1)%max(1,args.steps//5)==0:print(name,step+1,'train loss',round(float(loss),4),flush=True)
        if dev.type=='cuda':torch.cuda.synchronize()
        sec=time.perf_counter()-start
        model.eval();v_loss=0.;v_correct=0;count=0
        with torch.inference_mode():
            for _ in range(32):
                x,y=samples(val,args.batch);out_logits=model(x)
                v_loss+=float(F.cross_entropy(out_logits.reshape(-1,len(chars)),y.reshape(-1),reduction='sum'))
                v_correct+=(out_logits.argmax(-1)==y).sum().item();count+=y.numel()
        row={'model':name,'params':sum(p.numel() for p in model.parameters()),'train_sec':sec,'validation_ppl':math.exp(min(25,v_loss/count)),'validation_token_acc':v_correct/count}
        print(json.dumps(row,ensure_ascii=False),flush=True);out.append(row)
        torch.save({'state':model.cpu().state_dict(),'vocab':chars,'context':args.context,'block':args.block,'dim':args.dim,'depth':args.depth,'model':name},args.output/f'{name}.pt')
    (args.output/'results.json').write_text(json.dumps({'source':str(args.text),'characters':len(raw),'train_characters':len(train),'validation_characters':len(val),'results':out,'limitations':['Contiguous tail held out, but duplicate documents may leak if source itself contains duplicates','Character-level parallel block predictor, not GPT-scale autoregressive LLM','Fixed block independent decoding without feedback inside the block']},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
