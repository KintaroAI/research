"""F619 search. One shared learned merger is applied recursively, before a cue arrives."""
from functools import lru_cache
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from recsa_partition import levels
from .audit import load, require
from .flat import Flat, cache, dot, rank
from .model import digest
from .pairs import select

D = 768
SEED = 619
ARMS = ("A", "B", "C", "D0", "D")


class Merger(nn.Module):
    """Each output has its own two-child anchor. D shares attention across both anchors."""
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS[1:]:
            raise ValueError(arm)
        self.arm = arm
        self.slots = 2 if arm in ("D", "D0") else 1
        if arm == "B":
            self.gate = nn.Linear(D, 1, bias=False)
            nn.init.zeros_(self.gate.weight)
        elif arm in ("C", "D"):
            self.project = nn.Linear(D, 96)
            self.block = nn.TransformerEncoderLayer(96, 4, 192, dropout=0.,
                    activation="gelu", batch_first=True, norm_first=True)
            self.head = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, D))
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def groups(self, x):
        # Complete groups are batched. A partial tail can have one, two or three
        # inputs. There is no padding key in self attention. A lone input passes.
        b, n, _ = x.shape
        if n == 1:
            return x
        left, right = x[:, :n//2*2:2], x[:, 1::2]
        if self.arm == "B":
            weight = self.gate((left-right)*D**.5).sigmoid()
            return F.normalize(left*weight+right*(1-weight), dim=-1)
        center = F.normalize(left + right, dim=-1)
        if self.arm == "D0":
            return torch.cat((center, x[:, -1:]), dim=1) if n%2 else center
        z = self.block(self.project(x*D**.5))
        anchors = (z[:, :n//2*2:2] + z[:, 1::2])*.5
        corrected = F.normalize(center + self.head(anchors)/D**.5, dim=-1)
        return torch.cat((corrected, x[:, -1:]), dim=1) if n%2 else corrected

    def forward(self, x):
        width = 2*self.slots
        n = len(x)//width*width
        if not len(x):
            return x
        parts = []
        if n:
            parts.append(self.groups(x[:n].reshape(-1,width,D)).reshape(-1,D))
        if n != len(x):
            parts.append(self.groups(x[None,n:]).reshape(-1,D))
        return parts[0] if len(parts) == 1 else torch.cat(parts)

    def stack(self, x, depth):
        stages = []
        for _ in range(depth):
            x = self(x)
            stages.append(x)
        return stages

    @torch.inference_mode()
    def encode(self, ordered):
        # Online CPU evaluation uses the same FP32 blocks as fitting.
        return [v.numpy() for v in self.stack(torch.from_numpy(ordered), 3)]


@lru_cache(maxsize=4)
def _load(arm, folder):
    net = Merger(arm)
    if arm != "D0":
        path = folder/f"{arm}.pt"
        meta = load(folder/"training.json")["arms"][arm]
        require(digest(path) == meta["sha256"], "unexpected route weights")
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval().requires_grad_(False).encode


def load_merger(arm):
    return _load(arm, Path(os.environ["ROUTE_MODELS"]))


def expand(ids, limit):
    out = (ids[:,None]*2 + np.arange(2)).reshape(-1)
    return out[out < limit]


def search(keys, order, owners, vectors, first, q, k, slots, exhaustive=False, widths=None):
    """Read only eligible children. Each live slot costs one comparison."""
    active = np.arange(len(first[-1]))
    work = 0
    for depth in (2,1,0):
        values = vectors[depth]
        if slots == 1:
            scores = dot(values[active] if depth != 2 else values,q)
            work += len(scores)
        else:
            # Never charge a missing slot or drop the lone trailing child.
            ids = 2*active[:,None]+np.arange(2)
            valid = ids < len(values)
            table = np.full(ids.shape, -np.inf)
            table[valid] = dot(values[ids[valid]] if depth != 2 else values,q)
            scores = table.max(axis=1)
            work += int(valid.sum())
        limit = (8 << depth)//slots if widths is None else widths[2-depth]
        width = len(active) if exhaustive else limit
        chosen = active[select(scores, first[depth][active], width)]
        if depth:
            active = expand(chosen, len(first[depth-1]))
        else:
            pos = (chosen[:,None]*2*slots + np.arange(2*slots)).ravel()
            ids = order[pos[pos < len(order)]]
    return dict(ranking=rank(ids, dot(keys[ids], q), owners, k),
                candidates=len(ids), reads=work+len(ids))


class Route(Flat):
    def __init__(self, bank, arm):
        super().__init__(bank)
        self.slots = 2 if arm in ("D0","D") else 1
        self.merge = load_merger(arm)
        self.order = np.empty(0, dtype=np.int64)
        self.vectors, self.first = [], []

    def flush(self):
        super().flush()
        n = len(self.keys)
        self.order = levels(self.keys, "Group", 610, order_only=True)[1] if n>1 else np.arange(n)
        self.vectors = self.merge(self.keys[self.order])
        self.first = [np.minimum.reduceat(self.order, np.arange(0,n,w*self.slots))
                      for w in (2,4,8)]

    def ask(self, question, k):
        if not self.records:
            return dict(ranking=[], reads=0, candidates=0)
        q, = self.bank.get(question,True)
        return search(self.keys,self.order,self.owners,self.vectors,self.first,q,k,self.slots)


def plugin(arm):
    return Route(cache(os.environ["E5_CACHE"]),arm)
