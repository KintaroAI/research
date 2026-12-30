"""Hold F415's tree and output fixed. Change only which branches get priority."""
from contextlib import contextmanager
from functools import partial
from unittest.mock import patch
import torch

import recsa_core as tree

NEW = ('Near4','Near2','Early4')


def reserve(name,rank,valid,current):
    if name=='Search':
        return current
    slot = torch.arange(valid.size(-1),device=valid.device)
    if name=='Early4':
        return current | (slot<3)
    assert name in ('Near2','Near4')
    return slot >= valid.sum(-1,keepdim=True)-int(name[-1])


def choices(keys,q,times,rot,c,k,latest=False,*,name):
    """Keep chronological order and powered coverage identical to F415."""
    assert not latest and c==k==8
    b,h,n,width = q.shape
    depth = len(keys)-1
    ids = torch.arange(keys[-1].size(-2),device=q.device).expand(b,h,n,-1)
    valid = ids <= (times[:,None]//c**depth)
    for level in range(depth,-1,-1):
        slot = torch.arange(ids.size(-1),device=q.device)
        distance = (valid.sum(-1,keepdim=True)-1-slot).clamp_min(0)
        qr = tree.rotate(q.unsqueeze(-2),rot[0][distance],rot[1][distance])
        score = (qr*tree.gather(keys[level],ids)).sum(-1)*width**-.5
        if not level:
            yield level,ids,score,valid,valid
            return
        forced = reserve(name,score,valid,ids==(times[:,None]//c**level))
        rank = score.detach().masked_fill(forced,torch.inf).masked_fill(~valid,-torch.inf)
        pick = rank.topk(min(k,ids.size(-1)),sorted=False).indices.sort(-1).values
        yield level,ids,score,valid,valid.scatter(-1,pick,False)
        ix = (ids.gather(-1,pick).unsqueeze(-1)*c+torch.arange(c,device=q.device)).flatten(-2)
        valid = valid.gather(-1,pick).repeat_interleave(c,-1)&(ix<=times[:,None]//c**(level-1))
        ids = ix.clamp_max(keys[level-1].size(-2)-1)


@contextmanager
def routing(name):
    # Only replace the policy while this single-threaded experiment runs.
    # Keep the archived reader, optimizer and evaluator unchanged.
    assert name in (*NEW,'Search')
    with patch.object(tree,'candidates',partial(choices,name=name)):
        yield


def check(device):
    torch.manual_seed(4271)
    n = 779
    q,key,v = torch.randn(3,1,1,n,8,device=device)
    identity = torch.stack([torch.ones(n,4,device=device),torch.zeros(n,4,device=device)])
    keys,values,_ = tree.build(key,v,None,8,8)
    times = torch.arange(n,device=device)
    ref = list(tree.candidates(keys,q,times,identity,8,8))
    for name in ('Search',*NEW):
        stages = list(choices(keys,q,times,identity,8,8,name=name))
        covered = torch.zeros(n,n,device=device,dtype=torch.int32)
        for before,(level,ix,logits,valid,kept) in zip(ref,stages,strict=True):
            assert torch.equal(valid.sum(-1),before[-2].sum(-1))
            assert torch.equal(kept.sum(-1),before[-1].sum(-1))
            if name=='Search':
                assert torch.equal(ix,before[1]) and torch.equal(kept,before[-1])
            size = 8**level
            row,col = torch.where(kept[0,0])
            address = ix[0,0,row,col,None]*size+torch.arange(size,device=device)
            covered.index_put_((row[:,None].expand_as(address),address),torch.ones_like(
                address,dtype=covered.dtype),accumulate=True)
            if level:
                # Direct unpadded reference, one ranking per prefix.
                for scores,mask,left in zip(logits[0,0].tolist(),valid[0,0].tolist(),
                                              kept[0,0].tolist(),strict=True):
                    count = sum(mask)
                    force = {count-1}
                    if name.startswith('Near'):
                        force.update(range(max(0,count-int(name[-1])),count))
                    if name=='Early4':
                        force.update(range(min(3,count)))
                    order = sorted(range(count),key=lambda i:(i in force,scores[i]),reverse=True)
                    assert set(order[:8])=={i for i in range(count) if not left[i]}
        assert torch.equal(covered,torch.ones_like(covered).tril())
