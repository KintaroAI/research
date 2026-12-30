"""A visible packet predicts its 16-ID sibling. No parent or target enters that path."""
import copy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from subword_common import Step, cosine
from subword_tree import Tree

ARMS = ('Copy', 'Shift', 'Sibling')
BATCH, STEPS = 32, 8192
CHECKS = (0,512,2048,4096,8192)
EMA = .004


def schedule(train):
    offsets = np.random.default_rng(3272).integers(len(train)-63,size=STEPS*BATCH)
    natural = train[offsets[:,None]+np.arange(64)].copy()
    rng = np.random.default_rng(3273)
    pos = rng.random(natural.shape,dtype='f4').argsort(axis=1)[:,:8].copy()
    altered = natural.copy()
    np.put_along_axis(altered,pos,rng.integers(10000,size=pos.shape,dtype='<u2'),axis=1)
    return offsets, np.stack([natural,altered],axis=1).reshape(STEPS,BATCH,2,64),cosine(STEPS,256,.00005)


def branches(tree, spans):
    """Each call to merge covers two 8-ID leaves of the same 16-ID span."""
    return tree.merge(tree.encode(spans.reshape(-1,8)),1).reshape(-1,512)


def targets(h):
    x = h.detach().float()
    x = x - x.mean(0)
    return F.normalize(x * torch.rsqrt(x.square().mean(0)+1e-6),dim=-1)


def align(teaching, shifted):
    pairs = teaching.reshape(-1,2,2,512).flip(2)
    if shifted:
        pairs = pairs.roll(1,0)
    return pairs.flatten(0,2)


class Student(nn.Module):
    def __init__(self,tree):
        super().__init__()
        self.tree = tree
        self.teacher = copy.deepcopy(tree).requires_grad_(False)
        self.key = nn.Sequential(nn.LayerNorm(512), nn.Linear(512,256), nn.GELU(),
                                 nn.Linear(256,128),nn.LayerNorm(128))
        self.direction = nn.Parameter(torch.randn(2,128)*.02)
        self.predictor = nn.Sequential(nn.Linear(128,512), nn.GELU(),nn.Linear(512,512))

    def predict(self, packets):
        z = self.key(packets.float()).view(-1,2,128)
        y = self.predictor((z+self.direction).reshape(-1,128))
        return F.normalize(y.float(),dim=-1)

    @torch.no_grad()
    def track(self):
        torch._foreach_lerp_(list(self.teacher.parameters()),list(self.tree.parameters()),EMA)

    def losses(self, batch, arm):
        natural,altered = batch.unbind(1)
        rec,*detail = self.tree.objective(altered)
        pred = self.predict(branches(self.tree,natural))
        with torch.no_grad():
            bank = targets(branches(self.teacher,natural))
        pair = 1-(pred*align(bank,arm=='Shift')).sum(-1).mean()
        return rec+(0. if arm=='Copy' else 1.)*pair,rec,pair,*detail


def fresh(directory):
    torch.manual_seed(3271)
    tree = Tree('Mean')
    tree.load_state_dict(torch.load(directory/'Eight.pt',weights_only=True,map_location='cpu'))
    return Student(tree).cuda()


class Update(Step):
    def __init__(self,model,batch,arm):
        assert arm in ARMS
        super().__init__(model,batch,lambda m,x:m.losses(x,arm))

    def compute(self):
        out = super().compute()
        self.model.track()
        return out
