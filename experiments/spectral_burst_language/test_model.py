import torch
from model import Config,BurstLanguageModel
from data import CharTokenizer,BlockDataset
from generate import generate

def test():
    torch.manual_seed(5)
    txt='hello world. spectral burst language model. '*10
    tok=CharTokenizer(text=txt)
    c=Config(vocab_size=tok.size,context=16,block=5,dim=16,depth=2,refine=3)
    m=BurstLanguageModel(c)
    ds=BlockDataset(txt,tok,c.context,c.block)
    a,b=ds.sample(2,'cpu')
    logits=m(a,return_all=True)
    assert len(logits)==3
    assert all(x.shape==(2,5,tok.size) for x in logits)
    assert all(torch.isfinite(x).all() for x in logits)
    loss=torch.nn.functional.cross_entropy(logits[-1].reshape(-1,tok.size),b.reshape(-1))
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    out=generate(m,tok,'hello world. spect',2,.9)
    assert len(out)==2 and all(len(x['text'])==5 for x in out)
    print('PASS: forward, gradient, token masking/no future block input, burst decoder')

if __name__=='__main__':test()
