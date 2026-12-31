"""Read independent period-delimited statements with two learned word scores."""
import torch
from torch import nn
from torch.nn import functional as F


class Selector(nn.Module):
    """The only trained parameters. Accepts one vector per distinct word, no sequence."""
    def __init__(self,width=2048):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(width,128),nn.GELU(),nn.Linear(128,2))

    def forward(self,words):
        return self.net(F.rms_norm(words,(words.shape[-1],)))


def split(text):
    if not text.endswith("."):
        raise ValueError("expected complete statements")
    sentences=[s.split() for s in text[:-1].split(".")]
    if any(not t for t in sentences):
        raise ValueError("empty statement")
    return sentences


def weight(scores,indices):
    """Per sentence. -1 is padding. No cross-record or between-slot interaction."""
    logits=scores[indices].transpose(-1,-2)
    valid=indices[...,None,:]>=0
    return logits.masked_fill(~valid,-torch.inf).softmax(-1)


def pool(values,indices,probs):
    # The first lexical position has no leading space. All others have one.
    words=values[1][indices].float()
    out=probs@words
    first=probs[:,0,:1]@values[0][indices[:,0]].float()
    return torch.cat((first,out.flatten(1,2)[:,1:]),dim=1)


class Vocabulary:
    """Just a cache of frozen embedding lookups, built separately on each panel."""
    def __init__(self,reader,texts):
        self.words=sorted(set(w for text in texts for s in split(text) for w in s))
        self.lookup={w:i for i,w in enumerate(self.words)}
        self.width=max(len(s) for text in texts for s in split(text))
        def vector(word):
            tokens=reader.tokenizer.encode(word,add_special_tokens=False)
            return reader.embed(torch.tensor(tokens,device="cuda")).float().mean(0)
        self.values=torch.stack([torch.stack([vector(lead+w) for w in self.words]) for lead in (""," ")])

    def encode(self,texts):
        rows=[[[self.lookup[w] for w in s]+[-1]*(self.width-len(s)) for s in split(text)] for text in texts]
        return torch.tensor(rows,device=self.values.device)

    def select(self,selector,indices,hard=False):
        scores=selector(self.values[1])
        probs=weight(scores,indices)
        if hard:
            probs=F.one_hot(probs.argmax(-1),num_classes=indices.shape[-1]).float()
        return pool(self.values,indices,probs),probs

    def oracle(self,ids,desired):
        match=ids[...,None,:]==desired[...,None]
        if not torch.all(match.sum(-1)==1):
            raise ValueError("Each desired word must occur exactly once per clause")
        return pool(self.values,ids,match.float())

    def report(self,selector,ids,gold):
        output,w=self.select(selector,ids)
        picks=ids.gather(-1,w.argmax(-1))
        rate=(picks==gold).float().mean((0,1))
        reversed_rate=(picks==gold.flip(-1)).float().mean((0,1))
        return dict(expected=rate.tolist(),reversed=reversed_rate.tolist(),
                    hits=(picks==gold).sum((0,1)).tolist(),n=ids.shape[0]*ids.shape[1],
                    confidence=w.amax(-1).mean((0,1)).tolist())


def initialize(seed=594):
    torch.manual_seed(seed)
    model=Selector().cuda()
    return model,torch.optim.AdamW(model.parameters(),lr=.001,fused=True)

