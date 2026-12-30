"""Checks for the actual transported bytes and training graph of F298."""
from contextlib import nullcontext
import unittest

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend,sdpa_kernel

import audit298
import edge_tree as tree
from test_subword_trits import edge


def path_test(m,x):
    from subword_tree import Tree
    source = x.clone()
    d = source.device
    context = sdpa_kernel(SDPBackend.FLASH_ATTENTION) if d.type=='cuda' else nullcontext()
    with context,torch.autocast(d.type,dtype=torch.bfloat16,enabled=d.type=='cuda'):
        with torch.no_grad():
            packets = tree.written(m,source,True)
            roots = m.tree(source)
            for i,p in enumerate(packets):
                size = 96 if m.policy!='Root' or i==3 else 1024
                assert p.shape==(len(source)*(8>>i),size)
                assert torch.equal(tree.decode_bytes(p,d,True),roots[i])
            value,edges = m.descend(roots[-1],3)
            source.zero_()
            for p in packets[:-1]:
                p.fill(0)
            other,trace = tree.opened(m,packets[3],3,True)
            assert torch.equal(value,other)
            for i,p in trace.items():
                if m.policy=='Both':
                    assert torch.equal(tree.decode_bytes(p,d,True),edges['down3'+str(i)])
            donor = np.roll(packets[-1],len(x)//2,axis=0)
            different = tree.opened(m,donor,3)[0]
            assert not torch.equal(value,different)
            assert torch.equal(value.reshape(len(x),64,-1).roll(len(x)//2,dims=0),
                               different.reshape(len(x),64,-1))
        roots = Tree.tree(m,x)
        logits,edges = m.descend(roots[-1],3)
        boundaries = roots+list(edges.values())
        for b in boundaries:
            b.retain_grad()
        loss = F.cross_entropy(logits.flatten(0,1),x.flatten())
    loss.backward()
    assert len(boundaries)==7 and all(y.grad.norm(dim=-1).min()>0 for y in boundaries)


class EdgeTests(unittest.TestCase):
    def test_gradient_and_logits(self):
        torch.manual_seed(2981)
        x = torch.randint(10000,(2,64))
        for name in tree.ARMS:
            path_test(tree.Edges(name),x)

    def test_policy(self):
        for k,name in enumerate(tree.ARMS):
            self.assertEqual([tree.discrete(name,'write',i) for i in range(4)],
                             [k>0]*3+[True])
            self.assertEqual([tree.discrete(name,'read',i) for i in range(3)],[k==2]*3)
        with self.assertRaises(AssertionError):
            tree.discrete('Both','read',3)

    def test_byte_format(self):
        edge('Hybrid','cpu')
        with self.assertRaises(AssertionError):
            tree.decode_bytes(np.zeros((2,95),dtype='u1'),'cpu')

    def test_collapse(self):
        z = audit298.inventory(np.zeros((24,96),dtype='u1'))
        self.assertEqual(z,dict(top=1.,constant=512,entropy=0.,unique=1))

    def test_boundary(self):
        a = dict(Both=dict(acc=.8,shuffle=.49,depths={'0':dict(written=dict(top=.05))}))
        d = {'Both-Root':dict(ci95=[-.049,.01])}
        self.assertEqual(audit298.verdict(a,d)[1],'success')
        d['Both-Root']['ci95'][0] = -.05
        self.assertEqual(audit298.verdict(a,d)[1],'negative')


if __name__=='__main__':
    unittest.main()
