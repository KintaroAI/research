"""F410. Choose a closed packet with a vote from its strongest child."""
import numpy as np
import torch

import traverse_path as path
import trit_wire

BUDGETS = (1,4,16,128)
LABELS = ('Sum1','Sum4','Sum16','Sum128','Child','Damaged')


def shortlist(query,key,count):
    """Exact top-k with the F405 score and earliest-address tie rule."""
    assert len(key)>=count and torch.isfinite(key).all() and torch.isfinite(query).all()
    all_keys = key.double().T
    # CPU GEMM can use different reduction orders on tail columns. Exact duplicates
    # must compare equally even if their matrix-product scores differ by a few ulps.
    _,first,which = np.unique(key.cpu().numpy(),axis=0,return_index=True,return_inverse=True)
    tied = len(first)<len(key)
    if tied:
        source = torch.as_tensor(first[which.ravel()],device=key.device)
    indexes,values = [],[]
    for x in query.double().split(512):
        score = x@all_keys
        if tied:
            score = score.index_select(1,source)
        pos = torch.argsort(score,dim=1,descending=True,stable=True)[:,:count].contiguous()
        indexes.append(pos)
        values.append(score.gather(1,pos))
    return torch.cat(indexes),torch.cat(values)


def strongest(q,k):
    return (q.double()[:,None,None,:]*k.double()).sum(-1).amax(-1)


def shifts(n):
    offsets = np.random.default_rng(4101).integers(1,16,size=n)
    slots = np.arange(16)
    source = (slots-offsets[:,None])%16
    assert np.all(source!=slots)
    np.testing.assert_array_equal(np.sort(source,axis=1),np.tile(slots,(n,1)))
    return source


def decide(pos,packet,child):
    """Break ties by incoming rank. A damaged score changes the selection only."""
    n = len(pos)
    assert packet.shape==child.shape==pos.shape and torch.isfinite(packet).all() and torch.isfinite(child).all()
    assert packet.shape[1]==128
    total = packet+child
    original = child[:,:16]
    donor = torch.as_tensor(shifts(n),device=child.device)
    moved = original.gather(1,donor)
    scores = {'Sum'+str(k):total[:,:k] for k in BUDGETS}
    scores.update(Child=original,Damaged=packet[:,:16]+moved)
    return {k:pos.gather(1,z.argmax(1,keepdim=True)).flatten().cpu().numpy().astype('<u2')
            for k,z in scores.items()}


def project(net,packets):
    x = trit_wire.unpack(packets.reshape(-1,96),'Hybrid','cuda')
    return path.fixed_keys(net,x,1)


@torch.no_grad()
def candidates(net,packet,query,key):
    """Actually score 16 closed packets per query. Use a separate key cache to check budgets."""
    pos,values = shortlist(query[:,0],key,128)
    selected = pos.cpu().numpy().astype('<u2')
    halves = packet.reshape(-1,96)
    cache = project(net,halves)
    live = []
    for start in range(0,len(query),512):
        sl = slice(start,start+512)
        x = project(net,halves[selected[sl,:16]]).reshape(-1,16,2,path.KEY)
        live.append(strongest(query[sl,1],x))
        assert torch.equal(x,cache[pos[sl,:16]])
    vote = torch.cat(live)
    blocks = []
    for start in range(0,len(query),512):
        sl = slice(start,start+512)
        x = cache[pos[sl]]
        blocks.append(strongest(query[sl,1],x))
    all_values = torch.cat(blocks)
    assert torch.equal(vote,all_values[:,:16])
    all_values[:,:16] = vote
    return selected,cache,decide(pos,values,all_values)


def changes(base,item):
    return dict(gained=int((item&~base).sum()),lost=int((base&~item).sum()))


def outcome(hits):
    def difference(k):
        return hits['Sum16'].astype(int)-hits[k]
    delta = np.hstack([difference(k) for k in ('Sum1','Damaged','Child','Sum4','Sum128')])
    records = delta.reshape(-1,8,delta.shape[1]).mean(1)
    rng = np.random.default_rng(4102)
    n = len(records)
    boot = np.concatenate([records[rng.integers(n,size=(100,n))].mean(1) for _ in range(50)])
    bands = np.vstack([records.mean(0),np.quantile(boot,[.025,.975],axis=0)]).T
    labels = [k+m for k in ('Sum1','Damaged','Child','Sum4','Sum128') for m in ('Place','Joint')]
    intervals = dict(zip(labels,bands.tolist(),strict=True))
    checks = dict(place=intervals['Sum1Place'][1]>=.05,joint=intervals['Sum1Joint'][1]>=.005,
                  damage_place=intervals['DamagedPlace'][1]>0,damage_joint=intervals['DamagedJoint'][1]>0)
    return dict(decision='success' if all(checks.values()) else 'negative',paired=intervals,checks=checks)
