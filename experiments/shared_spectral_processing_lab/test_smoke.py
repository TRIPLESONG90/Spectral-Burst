import torch
from experiment import EpisodeGenerator,SingleProcess,SplitMemoryProcess,SharedMultiHeadProcess
src=EpisodeGenerator(seed=71)
x,t,s,ts,q,y=src.batch(4,64)
assert x.shape==(4,514)
assert s.shape==(4,528)
assert t.shape==ts.shape==(4,64)
assert (0<=y).all() and (y<64).all()
for model,features,temp in [(SingleProcess(),x,t),(SharedMultiHeadProcess(),x,t),(SplitMemoryProcess(),s,ts)]:
  out=model(features,temp,q)
  assert out.shape==(4,64) and torch.isfinite(out).all()
  loss=torch.nn.functional.cross_entropy(out,y)
  loss.backward()
  assert any(p.grad is not None for p in model.parameters())
print('smoke OK, forward/backward and memory shapes')
