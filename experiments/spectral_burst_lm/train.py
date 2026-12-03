"""Train/evaluate on synthetic reversing digits; not a general text corpus."""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import torch
import torch.nn.functional as F
from model import BurstConfig, SpectralBurstLM

def get_batch(batch_size, seq_len, device):
    x = torch.randint(1, 10, (batch_size, seq_len), device=device)
    y = torch.flip(x, dims=(1,))
    return x, y

def evaluate(model, n_batches=8, batch_size=128, device='cpu'):
    model.eval()
    exact = token_correct = total = 0
    with torch.inference_mode():
        for _ in range(n_batches):
            x,y = get_batch(batch_size, model.cfg.seq_len, device)
            pred = model(x).argmax(-1)
            exact += (pred == y).all(dim=1).sum().item()
            token_correct += (pred == y).sum().item()
            total += y.numel()
    model.train()
    return {"token_accuracy": token_correct/total, "sequence_accuracy": exact/(n_batches*batch_size)}

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--steps', type=int, default=300, help='gradient updates')
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--seq-len', type=int, default=8)
    p.add_argument('--dim', type=int, default=48)
    p.add_argument('--depth', type=int, default=4)
    p.add_argument('--lr', type=float, default=0.003)
    p.add_argument('--out', default='spectral_burst.pt')
    p.add_argument('--seed', type=int, default=42)
    a=p.parse_args()
    torch.manual_seed(a.seed);random.seed(a.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg = BurstConfig(seq_len=a.seq_len, dim=a.dim, steps=a.depth)
    model = SpectralBurstLM(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    print('device',device,'parameters',sum(p.numel() for p in model.parameters()),flush=True)
    for i in range(1,a.steps+1):
        x,y=get_batch(a.batch,a.seq_len,device)
        outputs=model(x,return_all=True)
        # Deep supervision ensures intermediate steps can be burst-decoded.
        losses = [F.cross_entropy(l.reshape(-1, cfg.vocab_size),y.reshape(-1)) for l in outputs]
        loss = sum(losses)/len(losses)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step()
        if i==1 or i%100==0 or i==a.steps:
            metrics=evaluate(model,n_batches=4,device=device)
            print(json.dumps({'step':i,'loss':round(loss.item(),4),**metrics}),flush=True)
    checkpoint={'config':vars(cfg),'model':model.state_dict(),'metrics':evaluate(model,device=device),'task':'reverse_digits'}
    torch.save(checkpoint,a.out)
    x,y=get_batch(5,a.seq_len,device)
    pred,step,log=model.burst(x,threshold=0.90)
    for j in range(5):
        print('input', ''.join(map(str,x[j].tolist())),'expected', ''.join(map(str,y[j].tolist())), 'burst', ''.join(map(str,pred[j].tolist())), 'internal_steps',step)
    print('saved',a.out)
if __name__=='__main__':main()
