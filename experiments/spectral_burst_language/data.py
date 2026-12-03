"""Character tokenizer and corpus sampling. Unicode character-level to keep dependencies minimal."""
import json
import torch

class CharTokenizer:
    def __init__(self,text=None,chars=None):
        self.chars=chars if chars is not None else sorted(set(text))
        self.itos=['<PAD>']+self.chars
        self.stoi={s:i for i,s in enumerate(self.itos)}
    def encode(self,text):
        missing=set(text)-set(self.stoi)
        if missing: raise ValueError(f'Unseen characters: {repr("".join(sorted(missing)))}; train on a richer corpus.')
        return [self.stoi[x] for x in text]
    def decode(self,ids):
        return ''.join(self.itos[i] if i!=0 else '' for i in ids)
    @property
    def size(self):return len(self.itos)

class BlockDataset:
    def __init__(self,text,tok,context,block):
        self.ids=torch.tensor(tok.encode(text),dtype=torch.long)
        self.context=context;self.block=block
        assert len(self.ids)>context+block+20,'Corpus too short'
    def sample(self,batch,device):
        ix=torch.randint(0,len(self.ids)-self.context-self.block,(batch,))
        a=ix[:,None]+torch.arange(self.context)
        b=ix[:,None]+self.context+torch.arange(self.block)
        return self.ids[a].to(device),self.ids[b].to(device)
