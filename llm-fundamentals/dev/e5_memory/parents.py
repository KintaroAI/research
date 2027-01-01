"""F617. Construct an ABCD vector from AB and CD alone."""
from functools import lru_cache
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .audit import load, require
from .flat import cache
from .model import digest
from .pairs import Pairs
from .quads import Quads


class Parent(nn.Module):
    """Two exchangeable children and a learned correction to the unit mean."""
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(768,128)
        self.block = nn.TransformerEncoderLayer(128,4,256,dropout=0.,activation="gelu",
                                                batch_first=True,norm_first=True)
        self.final = nn.LayerNorm(128)
        self.out = nn.Linear(128,768)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, children):
        base = F.normalize(children.sum(1),dim=-1)
        x = self.project(children * (768 ** .5))
        y = self.final(self.block(x)).mean(1)
        return F.normalize(base + self.out(y)/(768 ** .5),dim=-1)


@lru_cache(maxsize=1)
def load_model(path):
    info = load(path.with_name("training.json"))
    require(digest(path) == info["sha256"], "wrong trained parent")
    model = Parent()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval().requires_grad_(False)


def get_parent():
    return load_model(Path(os.environ["PARENT_MODEL"]))


def combine(pairs, model=None):
    """The last group with only AB passes it unchanged through both methods."""
    n = len(pairs)//2
    result = np.empty(((len(pairs)+1)//2,768), dtype=np.float32)
    if n:
        joint = pairs[:2*n].reshape(n,2,768)
        if model is None:
            total = joint.sum(axis=1,dtype=np.float64)
            result[:n] = total/np.maximum(1.e-12,np.linalg.norm(total,axis=1,keepdims=True))
        else:
            with torch.inference_mode():
                result[:n] = model(torch.from_numpy(joint.astype("f4"))).numpy()
    if len(pairs)%2:
        result[-1] = pairs[-1]
    if len(result) and not np.allclose(np.linalg.norm(result,axis=1),1.,atol=1.e-5):
        raise ValueError("non-unit parent")
    return result


class Recursive(Pairs):
    # Share the exact F616 search, while avoiding any access to original token IDs.
    ask = Quads.ask

    def __init__(self, bank, arm, model=None, limit=16):
        super().__init__(bank,arm)
        self.model = model
        self.limit = limit
        self.messages = np.empty((0,768),dtype=np.float32)
        self.minimum = np.empty(0,dtype=np.int64)

    def flush(self):
        super().flush()
        if self.records:
            self.messages = combine(self.summaries, self.model)
            self.minimum = np.minimum.reduceat(self.order,np.arange(0,len(self.order),4))


def system(arm, kind):
    if kind not in ("mean","learned"):
        raise ValueError(kind)
    return Recursive(cache(os.environ["E5_CACHE"]), arm, get_parent() if kind=="learned" else None)
