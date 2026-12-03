"""Demo on a held-out sampled text context. NOT a general chat system."""
import argparse,torch
from models import make_models, TransformerTokenRead
from run_experiment import text_corpus

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',default='runs_text/spectral_token_read_text_c512_s42.pt');p.add_argument('--offset',type=int,default=1250);args=p.parse_args()
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    cfg=ck['config'];model_name=ck['model'];ctx=ck['context'];seed=ck['seed'];vocab=ck['vocab']
    train=text_corpus(seed*77+13,6000);val=text_corpus(seed*77+7913,1500)
    chars=sorted(set(train+val));assert len(chars)==vocab
    sti={c:i for i,c in enumerate(chars)};d=cfg['dim'];depth=cfg['depth'];block=cfg['block']
    models=make_models(vocab,ctx,block,d,depth)
    if model_name=='transformer_token_read':
        dim=ck['state_dict']['emb.weight'].shape[-1]
        models[model_name]=TransformerTokenRead(vocab,ctx,block,dim,depth)
    model=models[model_name];model.load_state_dict(ck['state_dict']);model.eval()
    start=max(0,min(args.offset,len(val)-ctx-block-1))
    prefix=val[start:start+ctx]
    expected=val[start+ctx:start+ctx+block]
    seq=torch.tensor([[sti[x] for x in prefix]])
    with torch.inference_mode(): pred=model(seq).argmax(-1).squeeze(0).tolist()
    decode=lambda z:''.join(chars[i] for i in z)
    print('MODEL',model_name,'CONTEXT',ctx,'BLOCK',block)
    print('PREFIX_TAIL:',repr(prefix[-110:]))
    print('EXPECTED:',repr(expected))
    print('PREDICTED:',repr(decode(pred)))

if __name__=='__main__':main()
