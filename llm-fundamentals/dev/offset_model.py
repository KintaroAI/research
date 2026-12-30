"""F370. Contrast an observed query with passages from earlier in a story."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BATCH, D, EPOCHS = 128,128,16
STEPS = (32768//BATCH)*EPOCHS
CHECKS = (0,256,1024,4096)
ARMS = ('Hard','Random')


def schedule(count):
    assert count==32768
    rng = np.random.default_rng(3706)
    return np.stack([rng.permutation(count) for _ in range(EPOCHS)]).reshape(STEPS,BATCH).astype('i4')


def rates():
    t = np.arange(STEPS,dtype='f8')
    decay = (t-128)/(STEPS-1-128)
    return np.where(t<128,.003*(1+t)/128,.0003+.0027*(1+np.cos(np.pi*decay))*.5)


def document_frequency(records):
    assert records.shape==(32768,64)
    counts = np.zeros(10000,dtype='i8')
    for row in records:
        counts[np.unique(row)] += 1
    return counts


def rarity(records,letters):
    counts = document_frequency(records)
    raw = np.log((1+len(records))/(1+counts))
    prior = np.clip(raw,.25,8).astype('f4')
    return dict(counts=counts,prior=prior,letters=np.asarray(letters,dtype=bool))


class Tower(nn.Module):
    """Separate per-word gates, pair scale and residual projection in each tower."""
    def __init__(self):
        super().__init__()
        self.gate = nn.Embedding(10000,1)
        nn.init.zeros_(self.gate.weight)
        self.project = nn.Linear(D,D,bias=False)
        nn.init.zeros_(self.project.weight)
        self.strength = nn.Parameter(torch.tensor(math.log(.25)))

    def forward(self,ids,features,prior,letters):
        scale = 2*torch.sigmoid(self.gate(ids).squeeze(-1))
        unigrams = prior.square()*scale*letters
        # Also include letter/punctuation boundaries in adjacent keys.
        weight = prior[:,:-1]*prior[:,1:]*(letters[:,:-1] | letters[:,1:])
        left,right = features[:,:-1],features[:,1:].roll(1,dims=-1)
        group = (features*unigrams.unsqueeze(-1)).sum(1)
        pair = (left*right*weight.unsqueeze(-1)).sum(1)
        x = group+self.strength.exp()*pair
        return F.normalize(x+self.project(x),dim=-1)


class Encoder(nn.Module):
    def __init__(self,prior,letters):
        super().__init__()
        self.register_buffer('prior',torch.as_tensor(prior,dtype=torch.float32).clone())
        self.register_buffer('letters',torch.as_tensor(letters,dtype=torch.bool).clone())
        self.embedding = nn.Embedding(10000,D)
        self.record = Tower()
        self.query = Tower()

    def forward(self,x):
        assert x.ndim==2 and x.shape[1] in (64,96)
        role = self.record if x.shape[1]==64 else self.query
        return role(x,self.embedding(x),self.prior[x],self.letters[x])


def fresh(features):
    torch.manual_seed(3705)
    return Encoder(features['prior'],features['letters'])


def scores(q,bank,additional):
    assert q.shape==bank.shape==(BATCH,D) and additional.shape==(BATCH,2,D)
    return torch.cat((q @ bank.T,(q[:,None]*additional).sum(-1)),dim=1)/.07


def batch_loss(model,records,queries,other,ix):
    # Each extra wrong passage is visible only to the corresponding query.
    q = model(queries[ix])
    chosen = torch.cat((ix,other[ix].flatten()))
    p = model(records[chosen])
    logits = scores(q,p[:BATCH],p[BATCH:].reshape(BATCH,2,D))
    labels = torch.arange(BATCH,device=q.device)
    loss = F.cross_entropy(logits,labels)
    return loss,(logits.argmax(1)==labels).float().mean()


@torch.no_grad()
def encode(model,ids):
    result = torch.cat([model(x).half() for x in ids.split(512)])
    values = result.cpu().numpy()
    assert values.shape==(len(ids),D) and np.isfinite(values).all()
    assert np.abs(np.linalg.norm(values.astype('f8'),axis=1)-1.).max()<.001
    return values
