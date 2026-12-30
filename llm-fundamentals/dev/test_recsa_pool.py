"""Independent explicit prefix walk, coverage, damage and optimizer controls."""
import math
import unittest
import numpy as np
import torch
from torch.nn import functional as F

from recsa_core import Pooler, sparse, dense_attention


def reference(q, key, val, rot, c, k, last):
    # One unpadded prefix, one head. Form every mean directly from raw tokens.
    def moved(x, pos):
        a, b = x.chunk(2)
        co, si = rot[:, pos]
        return torch.cat([a*co-b*si, b*co+a*si])
    n = len(q)
    extent = 1
    while extent*c*k < n:
        extent *= c
    starts = list(range(0, n, extent))
    exact = []
    while True:
        scores = []
        for j, start in enumerate(starts):
            score = moved(q[-1], len(starts)-1) @ moved(key[start:start+extent].mean(0), j)
            scores.append(float(score)/math.sqrt(key.size(-1)))
        compete = range(len(starts)-1)
        selected = {len(starts)-1, *sorted(compete, key=lambda j: j if last else scores[j],
                                           reverse=True)[:k-1]} if extent > 1 else set()
        expand = []
        for i, start in enumerate(starts):
            if i in selected:
                expand.extend(range(start, min(n, start+extent), extent//c))
            else:
                exact.append((scores[i], val[start:start+extent].mean(0)))
        if not expand:
            break
        starts = expand
        extent //= c
    return torch.tensor([v for v,_ in exact]).softmax(0) @ torch.stack([x for _,x in exact])


def controls(device):
    torch.manual_seed(4150)
    n, d = 83, 8
    q, key, val = torch.randn(3, 1, 1, n, d, device=device)
    freq = torch.arange(n, device=device)[:,None]*10000.**(-torch.arange(d//2,device=device)/(d//2))
    rot = torch.stack((freq.cos(), freq.sin()))
    for last in (False, True):
        traces = []
        got = sparse(q, key, val, rot, c=3, k=2, latest=last, traces=traces, chunk=n)
        cover = np.zeros((n, n), dtype=int)
        for level, ids, _, kept in traces[0]:
            ix = ids[0,0].cpu().numpy()
            for i, j in np.argwhere(kept[0,0].cpu().numpy()):
                start = int(ix[i,j])*3**level
                assert start + 3**level <= i+1
                cover[i,start:start+3**level] += 1
        np.testing.assert_array_equal(cover, np.tri(n))
        for i in (0, 1, 5, 6, 7, 13, 17, 18, 32, 53, 54, 59, 81, 82):
            want = reference(*(x[0,0,:i+1].cpu() for x in (q,key,val)),rot.cpu(),3,2,last)
            torch.testing.assert_close(got[0,0,i].cpu(),want,atol=3e-6,rtol=3e-6)
    pool = Pooler(d).to(device)
    with torch.no_grad():
        pool.last.weight.normal_()
        for length in (4, 17, 39, 83):
            qs, ks, vs = (x[:,:,:length] for x in (q,key,val))
            full = sparse(qs,ks,vs,rot,pool,c=3,k=28)
            torch.testing.assert_close(full,dense_attention(qs,ks,vs,rot),atol=2e-5,rtol=2e-5)
        before = sparse(q,key,val,rot,pool,c=3,k=2)
        corrupt = torch.cat((key[:,:,:39],key[:,:,39:]*1000),dim=2)
        after = sparse(q,corrupt,-corrupt,rot,pool,c=3,k=2)
        same = sparse(q,key,-key,rot,pool,c=3,k=2)
        assert torch.equal(same[:,:,:39],after[:,:,:39]) and not torch.equal(same,after)
        assert torch.isfinite(before).all()
    # No positional preference. A nonrecent branch must win with one key changed.
    q.fill_(1)
    key.zero_()
    val.zero_()
    key[:,:,3] = 100
    val[:,:,3] = 1
    rot[0].fill_(1)
    rot[1].zero_()
    good = sparse(q,key,val,rot,c=3,k=2)
    broken = sparse(q,key,torch.zeros_like(val),rot,c=3,k=2)
    assert good[0,0,-1,0] > .999 and broken[0,0,-1,0] == 0
    return dict(partition=(0,2*n),equivalence=(0,4),damage=(0,2))


class TestTree(unittest.TestCase):
    def test_causal(self):
        controls('cpu')

    def test_pool(self):
        p = Pooler(8)
        x = torch.randn(2,3,5,4,8)
        p.gate.data.zero_()
        y, reg = p(x)
        self.assertTrue(torch.equal(y, x.mean(-2)))
        self.assertEqual(float(reg.detach()),0)
        self.assertTrue(torch.isfinite(p(torch.ones_like(x))[0]).all())

    def test_adjoint(self):
        a = torch.randn(3,2,1,32,8,requires_grad=True)
        rot = torch.randn(2,32,4)
        pool = Pooler(8)
        sparse(*a,rot,pool,c=2,k=3,chunk=8).square().sum().backward()
        self.assertTrue(torch.isfinite(a.grad).all())
        self.assertTrue((a.grad.flatten(1).norm(dim=1)>0).all())
        self.assertGreater(float(pool.last.weight.grad.norm()),0.)


if __name__ == '__main__':
    unittest.main()
