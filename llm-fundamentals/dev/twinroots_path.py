"""F398. Route from a pair of independently stored 64-ID messages."""
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend

import trit_wire as wire
import traverse_path as prior
from subword_tree import Tree,BATCH

# First choose a closed message. Then its two potential 32s. Last, two 16s per 32.
RANGES = ((0,2),(0,2),(2,6))


def standardize(features):
    center,scale = [],[]
    for lo,hi in (*RANGES,(6,14)):
        var,mean = torch.var_mean(features[:,lo:hi].float(),dim=(0,1),correction=0)
        center.append(mean)
        scale.append(var.clamp_min(1e-12).rsqrt())
    return torch.stack(center),torch.stack(scale)


class Twin(prior.Router):
    def __init__(self,stats):
        super().__init__(stats)
        # Preserve the initialization of every shared head and emit one key per whole packet.
        self.maps[0] = prior.mlp(1)

    def objective(self,values):
        n = len(values)
        query = self.keys(values[:,6:],3)
        loss,stats = [],[]
        for d,(lo,hi) in enumerate(RANGES):
            a = query[:,d]
            b = self.keys(values[:,lo:hi],d).reshape(-1,prior.KEY)
            logits = (a@b.T).float()*20
            truth = torch.arange(8*n,device=logits.device)//(4>>d)
            idx = (truth//2*2)[:,None]+torch.arange(2,device=logits.device)
            selected = logits.gather(1,idx)
            loss.append(.5*(F.cross_entropy(logits,truth)+F.cross_entropy(selected,truth%2)))
            stats.append((selected.argmax(1)==truth%2).float().mean())
        return torch.stack(loss).mean(),*stats


def swap(packet):
    assert packet.shape==(len(packet),192) and packet.dtype==np.uint8
    return np.ascontiguousarray(packet.reshape(-1,2,96)[:,::-1]).reshape(-1,192)


def atlas(tree,packet,question):
    n = len(packet)
    assert packet.shape==(n,192)
    halves = wire.unpack(packet.reshape(-1,96),'Hybrid','cuda')
    # At depth 3 the earlier reader already uses the 32-record F367 matrix sizes.
    quarter = prior.compose(tree,halves,3)
    return torch.cat([halves.reshape(n,2,512),quarter.reshape(n,4,512),
                      prior.queries(tree,question)],dim=1).half()


@torch.no_grad()
def features(tree,ids):
    seq = torch.as_tensor(ids,device='cuda',dtype=torch.long).reshape(-1,64)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        root = torch.cat([Tree.tree(tree,chunk)[-1] for chunk in seq.split(BATCH)])
    packet = wire.pack(root,'Hybrid').reshape(-1,192)
    return atlas(tree,packet,ids.reshape(-1,8,16)[:,:,:8])


@torch.no_grad()
def exhaustive(net,values):
    n = len(values)
    q = prior.fixed_keys(net,values[:,6:],3).reshape(n,8,3,prior.KEY)
    score = []
    for d,(lo,hi) in enumerate(RANGES):
        k = prior.fixed_keys(net,values[:,lo:hi],d).reshape(n,1<<d,2,prior.KEY)
        z = (k[:,None]*q[:,:,d,None,None,:]).sum(-1)*20
        score.append(z)
    return torch.cat(score,2)


@torch.no_grad()
def live(tree,net,packet,cue,width):
    """Only 192 serialized bytes per record and a supplied cue reach this reader."""
    assert width in (1,2)
    n = len(packet)
    assert packet.shape==(n,192) and cue.shape==(n,8,8)
    q = prior.fixed_keys(net,prior.queries(tree,cue),3)
    halves = wire.unpack(packet.reshape(-1,96),'Hybrid','cuda')
    x = halves.reshape(n,2,2,256).repeat_interleave(8,0)
    addr,cost = prior.start(len(x),x.device)
    rows = torch.arange(len(x),device=x.device)
    logs = []
    for d in range(3):
        local = prior.logits(net,x,d,q[:,d])
        logs.append(local)
        addr,cost,take = prior.choose(addr,cost,local,1 if d==2 else width)
        if d==0:
            x = x[rows[:,None],take]
            continue
        if d==2:
            x = x[rows[:,None],take//2]
            take = take%2
        children = prior.compose(tree,x.flatten(0,1),4-d).reshape(len(rows),-1,2,256)
        x = children[rows[:,None],take]
    leaves = prior.compose(tree,x.squeeze(1),1).reshape(len(rows),2,2,256)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        answer = torch.cat([tree.read(y).argmax(-1) for y in leaves[:,1].contiguous().split(256)])
    return addr.reshape(n,8),answer.reshape(n,8,8),torch.cat(logs,1).view(n,8,-1,2)
