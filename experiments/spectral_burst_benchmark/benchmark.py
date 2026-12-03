"""CPU-reproducible paired benchmark: spectral burst vs transformer block predictor.
Not a benchmark of full autoregressive transformer decoding or a trained general LLM.
"""
import argparse,csv,json,sys,time,tracemalloc,random,math,os
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1]/'spectral_burst_language'
sys.path.insert(0,str(ROOT))
from model import Config,BurstLanguageModel
from data import CharTokenizer

class TransformerBlock(nn.Module):
    def __init__(self,vocab,context,block,dim=32,depth=2):
        super().__init__()
        self.emb=nn.Embedding(vocab,dim)
        self.pos=nn.Parameter(torch.randn(context,dim)*0.02)
        layer=nn.TransformerEncoderLayer(dim,4,dim*2,0.0,batch_first=True,norm_first=True)
        self.enc=nn.TransformerEncoder(layer,depth,enable_nested_tensor=False)
        self.slots=nn.Parameter(torch.randn(block,dim)*0.02)
        dec=nn.TransformerDecoderLayer(dim,4,dim*2,0.0,batch_first=True,norm_first=True)
        self.dec=nn.TransformerDecoder(dec,1)
        self.head=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,vocab))
    def forward(self,x):
        h=self.enc(self.emb(x)+self.pos)
        slot=self.slots.unsqueeze(0).expand(x.size(0),-1,-1)
        return self.head(self.dec(slot,h))

def create_corpus(seed=123):
    # Compositional Korean-language synthetic benchmark; not natural-language generalization.
    rng=random.Random(seed)
    actors=['연구원','기술자','학생','교사','개발자','관리자','분석가','로봇']
    objects=['모델','데이터','센서','문서','코드','영상','설비','신호']
    actions=['분석한다','검토한다','학습한다','기록한다','확인한다','개선한다','처리한다','전송한다']
    places=['실험실','공장','교실','연구소','사무실']
    mods=['오늘','내일','매일','가끔','지금','먼저']
    sentences=[f'{rng.choice(actors)}은 {rng.choice(places)}에서 {rng.choice(objects)}을 {rng.choice(mods)} {rng.choice(actions)}.\n' for _ in range(1600)]
    return sentences[:1280],sentences[1280:]

def windows(lines,tokenizer,context,block):
    arr=[]
    # Windows within each example; do not cross train/val boundary.
    for sentence in lines:
        ids=tokenizer.encode(sentence)
        if len(ids)<context+block: continue
        for j in range(len(ids)-context-block+1):
            arr.append(ids[j:j+context+block])
    if not arr:raise ValueError('No windows; decrease context/block')
    a=torch.tensor(arr,dtype=torch.long)
    return a[:,:context],a[:,context:]

def estimate_model_bytes(model):
    return sum(p.numel()*p.element_size() for p in model.parameters())

def evaluate(model,x,y,batch,device):
    model.eval();loss=0.;correct=0;total=0;exact=0
    with torch.inference_mode():
        for i in range(0,len(x),batch):
            a=x[i:i+batch].to(device); b=y[i:i+batch].to(device)
            lg=model(a)
            loss+=F.cross_entropy(lg.flatten(0,1),b.flatten(),reduction='sum').item()
            pred=lg.argmax(-1)
            correct+=(pred==b).sum().item();exact+=(pred==b).all(-1).sum().item();total+=b.numel()
    model.train()
    return {'nll':loss/total,'ppl':math.exp(min(30,loss/total)),'token_accuracy':correct/total,'block_accuracy':exact/len(x)}

def bench_forward(model,device,batch,context,block,vocab,reps=100):
    model.eval();x=torch.randint(1,vocab,(batch,context),device=device)
    with torch.inference_mode():
        for _ in range(10):model(x)
        if device=='cuda':torch.cuda.synchronize()
        t=time.perf_counter()
        for _ in range(reps):model(x)
        if device=='cuda':torch.cuda.synchronize()
    return (time.perf_counter()-t)/reps

def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    train,val=create_corpus(args.seed)
    tok=CharTokenizer(text=''.join(train+val))
    # 8-char context & 8-char output allows sentence-local windows.
    tx,ty=windows(train,tok,args.context,args.block)
    vx,vy=windows(val,tok,args.context,args.block)
    device='cuda' if args.device=='auto' and torch.cuda.is_available() else ('cpu' if args.device=='auto' else args.device)
    cfg=Config(tok.size,args.context,args.block,args.spectral_dim,args.spectral_depth,args.refine)
    sp=BurstLanguageModel(cfg)
    # Find closest parameter count among small candidate models.
    candidates=[(d,k) for d in (20,24,28,32,36,40,44,48) if d%4==0 for k in (1,2,3)]
    choice=min(candidates,key=lambda q:abs(sum(p.numel() for p in TransformerBlock(tok.size,args.context,args.block,q[0],q[1]).parameters())-sum(p.numel() for p in sp.parameters())))
    tr=TransformerBlock(tok.size,args.context,args.block,*choice)
    result={'environment':{'pytorch':torch.__version__,'device':device,'threads':args.threads,'seed':args.seed},'task':'next 8 character token positions conditional on preceding 8 characters (parallel block prediction)','corpus':'synthetic templated Korean sentences; held-out distinct sampled sentences, overlapping templates','data':{'train_sentences':len(train),'val_sentences':len(val),'train_windows':len(tx),'val_windows':len(vx),'vocab':tok.size},'models':{}}
    for label,model in [('spectral_burst',sp),('transformer_block',tr)]:
        torch.manual_seed(args.seed+1)
        model=model.to(device)
        optim=torch.optim.AdamW(model.parameters(),lr=args.lr)
        pars=sum(p.numel() for p in model.parameters())
        start=time.perf_counter();last_loss=None
        model.train()
        for i in range(args.steps):
            ix=torch.randint(0,len(tx),(args.batch,))
            xx=tx[ix].to(device);yy=ty[ix].to(device)
            logits=model(xx)
            loss=F.cross_entropy(logits.reshape(-1,tok.size),yy.reshape(-1))
            optim.zero_grad(set_to_none=True)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optim.step()
            last_loss=loss.item()
        if device=='cuda':torch.cuda.synchronize()
        training=time.perf_counter()-start
        metrics=evaluate(model,vx,vy,128,device)
        forward=bench_forward(model,device,1,args.context,args.block,tok.size,reps=args.reps)
        forward16=bench_forward(model,device,16,args.context,args.block,tok.size,reps=max(20,args.reps//3))
        out={'parameters':pars,'parameter_bytes_fp32':estimate_model_bytes(model),'train_steps':args.steps,'train_wall_seconds':training,'last_batch_training_loss':last_loss,'validation':metrics,'inference_batch_1_ms':forward*1000,'inference_batch_16_ms':forward16*1000,'single_request_char_tokens_per_second':args.block/forward,'batch16_aggregate_char_tokens_per_second':16*args.block/forward16}
        result['models'][label]=out
        print(json.dumps({label:out},ensure_ascii=False),flush=True)
        torch.save({'model':model.state_dict(),'config':vars(cfg) if label=='spectral_burst' else {'vocab':tok.size,'context':args.context,'block':args.block,'dim':choice[0],'depth':choice[1]},'vocab':tok.chars},args.output/f'{label}.pt')
    result['limitations']=['Small synthetic character-level benchmark: not a general LLM test.','Both models output a fixed 8-character block in parallel; the baseline is NOT a standard causal next-token Transformer.','Model parameters are close, not identical; training compute and FLOPs not matched.','CPU latency excludes model load/tokenization and sequential multi-block generation.','CPU peak RAM is not reliably captured by Python tracemalloc for PyTorch tensor allocations; no measured VRAM in this environment.','Model file sizes and parameter bytes are reported as repeatable storage proxies, not runtime peak memory.','Confidence-fire intermediate exits not included in primary speed comparison.']
    (args.output/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=Path(__file__).parent)
    p.add_argument('--steps',type=int,default=300)
    p.add_argument('--batch',type=int,default=48)
    p.add_argument('--context',type=int,default=8)
    p.add_argument('--block',type=int,default=8)
    p.add_argument('--spectral-dim',type=int,default=48)
    p.add_argument('--spectral-depth',type=int,default=2)
    p.add_argument('--refine',type=int,default=2)
    p.add_argument('--lr',type=float,default=0.003)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--reps',type=int,default=80)
    p.add_argument('--device',default='auto')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);run(a)
