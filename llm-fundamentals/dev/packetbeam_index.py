"""F412. Static grouped and chronological indexes over frozen F405 half keys."""
from hashlib import sha256

import numpy as np
import torch

import beam_index as beam
from rerank_score import project,strongest

WIDTHS = (4,16,64)
KINDS = ('Grouped','Arrival')
LEAF = 4


def depth(n):
    h = (n//LEAF).bit_length()-1
    assert n==LEAF*(1<<h) and 4<h<=13
    return h


def cost(n,width):
    h = depth(n)
    assert 4<=width<=1<<h
    return sum(min(1<<d,2*width) for d in range(1,h+1)),width*LEAF


def build(x,kind):
    assert kind in KINDS and np.isfinite(x).all()
    key = x.astype('f8')
    n,h = len(key),depth(len(key))
    ids = np.arange(n,dtype='<u2')
    if kind=='Grouped':
        for d in range(h):
            for group in ids.reshape(1<<d,-1):
                a,b = beam.partition(key,group)
                group[:] = np.r_[a,b]
    np.testing.assert_array_equal(np.sort(ids),np.arange(n))
    leaves = ids.reshape(-1,LEAF)
    sums = key[leaves].sum(1)
    parents = np.empty((2*len(leaves)-2,key.shape[1]),dtype='<f2')
    while len(sums)>1:
        parents[len(sums)-2:2*len(sums)-2] = beam.units(sums)
        sums = sums[::2]+sums[1::2]
    np.testing.assert_allclose(sums[0],key.sum(0),atol=1e-8)
    assert np.isfinite(parents).all()
    return leaves,parents


def search(key,query,index,width):
    """Gather only visited summaries and the final four keys in each retained node."""
    n = len(key)
    h = depth(n)
    expected = cost(n,width)
    leaves = torch.as_tensor(index[0].astype('i8'),device=query.device)
    parents = torch.as_tensor(index[1],device=query.device,dtype=torch.double)
    bank = key.double()
    assert len(leaves)==1<<h
    trace = sha256()
    short,scores = [],[]
    for q in query.double().split(512):
        active = torch.ones(len(q),1,device=q.device,dtype=torch.long)
        visited = []
        for _ in range(h):
            nodes = torch.stack([2*active,2*active+1],dim=2).flatten(1)
            local = (parents[nodes-2]*q[:,None,:]).sum(-1)
            order = torch.argsort(local,dim=1,descending=True,stable=True)[:,:width]
            active = nodes.gather(1,order)
            visited.append(nodes)
        # Source order decides ties among the final packet keys.
        ids = leaves[active-len(leaves)].flatten(1).sort(1).values
        selective = (bank[ids]*q[:,None,:]).sum(-1)
        order = torch.argsort(selective,dim=1,descending=True,stable=True)[:,:16]
        short.append(ids.gather(1,order))
        scores.append(selective.gather(1,order))
        record = torch.cat([*visited,ids],dim=1)
        assert (record.shape[1]-ids.shape[1],ids.shape[1])==expected
        trace.update(record.cpu().numpy().astype('<u2').tobytes())
    return torch.cat(short),torch.cat(scores),trace.hexdigest()


def choose(net,wire,query,short,score):
    """Use F410's rule on exactly the shortlisted 16 packet bytes per question."""
    closed = wire.reshape(-1,96)
    positions = short.cpu().numpy().astype('<u2')
    parts = []
    for i in range(0,len(query),512):
        sl = slice(i,i+512)
        children = project(net,closed[positions[sl]]).reshape(-1,16,2,query.shape[-1])
        parts.append(strongest(query[sl],children))
    child = torch.cat(parts)
    assert torch.isfinite(child).all() and torch.isfinite(score).all()
    def select(z):
        return short.gather(1,z.argmax(1,keepdim=True)).flatten().cpu().numpy().astype('<u2')
    return positions,select(score+child),select(child)


def compare(hits,dense,work):
    lhs = hits['Grouped16'].astype(int)
    delta = np.hstack([lhs-hits['Arrival16'],lhs-dense,
                       hits['GroupedChild'].astype(int)-lhs])
    panel = delta.reshape(-1,8,6).mean(1)
    n = len(panel)
    rng = np.random.default_rng(4121)
    boot = np.concatenate([panel[rng.integers(n,size=(100,n))].mean(1) for _ in range(50)])
    labels = [k+m for k in ('Arrival','Dense','ChildMinusSum') for m in ('Place','Joint')]
    bands = np.vstack([panel.mean(0),np.quantile(boot,[.025,.975],axis=0)]).T
    pairs = dict(zip(labels,bands.tolist(),strict=True))
    checks = dict(cost=work<=512,retained=bool(2*lhs[:,1].sum()>=dense[:,1].sum()),
                  place=pairs['ArrivalPlace'][1]>0,joint=pairs['ArrivalJoint'][1]>0)
    return dict(checks=checks,paired=pairs,decision='success' if all(checks.values()) else 'negative')
