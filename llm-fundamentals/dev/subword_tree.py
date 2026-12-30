"""A differentiable binary tree. Only the two quantized vectors cross each edge."""
import torch
from torch import nn
from torch.nn import functional as F

from subword_codec import Codec, unit
from subword_model import FIRST, WIDTH, WORDS

ARMS = ('Mean','Vector')
BATCH = 32
DEPTHS = range(4)


def transmit(x):
    return unit(x).half().float()


class Tree(Codec):
    def __init__(self,arm):
        super().__init__(arm)
        assert arm in ARMS
        self.levels = nn.Parameter(torch.randn(3,WIDTH)*.005)
        self.queries = nn.Parameter(torch.randn(4,WIDTH)*.02)

    def exchange(self,inputs,prompts,d):
        """Each row is a separate sibling group or an independent root."""
        n = len(inputs)
        x = torch.cat((.32*inputs,prompts.expand(n,-1,-1)),dim=1)
        return self.base.hidden(x+self.levels[d-1])

    def merge(self,children,d):
        x = children.view(-1,4,WIDTH)
        req = self.base.table.weight[WORDS:FIRST]
        h = self.exchange(x,req,d)
        if self.arm=='Mean':
            return transmit(h[:,:4].reshape(-1,2,2,WIDTH).mean(2))
        return transmit(h[:,4:])

    def expand(self,parents,d):
        y = self.exchange(parents,self.queries,d)
        return transmit(y[:,2:]).view(-1,2,WIDTH)

    def tree(self,ids):
        nodes = [self.encode(ids.reshape(-1,8))]
        for d in range(1,4):
            nodes.append(self.merge(nodes[-1],d))
        return nodes

    def descend(self,x,d):
        """Saved-message inference. There is no reference to the original tree."""
        edges = {}
        for k in range(d,0,-1):
            x = self.expand(x,k)
            edges[f'down{d}{k-1}'] = x
        return self.read(x),edges

    def objective(self,ids):
        clean = self.tree(ids)
        penalties = []
        # Combine independent starting depths in one batch. The first group
        # predicts the one-step targets, the others continue their free rollout.
        roots = clean[-1]
        for d in (3,2,1):
            down = self.expand(roots,d)
            target = clean[d-1].detach()
            distance = 1-F.cosine_similarity(down[:len(target)],target,dim=-1)
            penalties.append(distance.mean())
            roots = torch.cat((clean[d-1],down),dim=0)
        logits = self.read(roots).float()
        costs = F.cross_entropy(logits.flatten(0,1),ids.flatten().repeat(4),reduction='none')
        ce = costs.view(4,-1).mean(1)
        aux = torch.stack(penalties).mean()
        return ce.mean()+.5*aux,*ce.unbind(),aux


def objective(model,ids):
    return model.objective(ids)
