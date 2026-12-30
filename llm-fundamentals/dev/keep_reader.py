"""F289. Train contrast on the full batch. Reconstruct one eighth of the same batch."""
import numpy as np
import torch
from torch import nn
from torch.nn.attention import SDPBackend,sdpa_kernel
from torch.nn import functional as F

from adapt_writer import Step,contrast

ARMS = ('Current','Both')


def partition(steps=8192):
    """Each consecutive 1,024 steps is one full pass over the same batch IDs."""
    assert steps==8192
    return np.arange(steps)[:,None]//1024*32+np.arange(32)[None,:]


def average(search,live,frozen):
    # Equal weight on the two text lengths and fixed total auxiliary weight.
    aux = torch.stack(live if frozen is None else [*live,*frozen]).mean()
    return search+4*aux


def decode(tree,message,ids):
    depth = {16:1,64:3}[ids.shape[1]]
    x = tree.descend(message,depth)[0].float().flatten(0,1)
    return F.cross_entropy(x,ids.flatten())


def losses(writer,old,pair,select):
    roots = [writer.path(ids)[-1] for ids in pair]
    match = contrast.contrast(*(writer.key(x) for x in roots))
    sub = [ids.index_select(0,select) for ids in pair]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        live = [decode(writer.tree,x.index_select(0,select),ids)
                for x,ids in zip(roots,sub,strict=True)]
        if old is None:
            frozen = None
        else:
            with torch.no_grad():
                archive = []
                for ids in sub:
                    x = old.encode(ids.reshape(-1,8))
                    for d in range(1,4 if ids.shape[1]==64 else 2):
                        x = old.merge(x,d)
                    archive.append(x)
            frozen = [decode(writer.tree,x,ids) for x,ids in zip(archive,sub,strict=True)]
    return match,live,frozen


class Update(Step):
    def __init__(self,writer,pair,old):
        self.old = old
        super().__init__(writer,pair)

    def compute(self):
        for opt in self.opts:
            opt.zero_grad(set_to_none=True)
        search,live,frozen = losses(self.model,self.old,self.pair[:2],self.pair[2])
        total = average(search,live,frozen)
        total.backward()
        norms = [nn.utils.clip_grad_norm_(m.parameters(),1.) for m in self.modules]
        for opt in self.opts:
            opt.step()
        return torch.stack([total.detach(),search.detach(),*norms,
                            *(x.detach() for x in live+(frozen or []))])
