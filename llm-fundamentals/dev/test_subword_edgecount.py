"""F507. CPU tests for orientation, hidden columns, forecast alignment and gates."""
from types import SimpleNamespace
import unittest

import torch
from torch import nn

import audit507
import edgecount_fit as fit
import edgecount_score as score
import edgepractice_fit as original


def example(label='Tree'):
    source = SimpleNamespace(design='Soft28',
        parent=nn.Sequential(nn.Linear(56,512),nn.GELU(),nn.LayerNorm(512),nn.Linear(512,28)),
        message=SimpleNamespace(readout=nn.Linear(28,32),scale=1.))
    return fit.Merge(label,source)


class TestCounts(unittest.TestCase):
    def test_held(self):
        actual = torch.tensor([2,3,4]*2)
        self.assertEqual(fit.counts(actual,'Right').tolist()[:3],[[0,0],[0,1],[1,1]])
        self.assertEqual(fit.counts(actual,'Left').tolist()[:3],[[0,0],[1,0],[1,1]])

    def test_start(self):
        x = torch.randn(6,4,28)
        n = torch.tensor([2,3,4]*2)
        for k in ('Tree','TreeLatest','TreeBroken'):
            layer = example(k)
            for orientation in fit.NAMES:
                self.assertTrue(torch.equal(fit.route(layer,x,n,orientation),
                                            original.route(layer,x,n,orientation)))

    def test_columns(self):
        layer = example()
        with torch.no_grad():
            layer.size.weight[:,0].fill_(2)
            layer.size.weight[:,1].fill_(3)
        x = torch.randn(6,2,28)
        base = layer.hidden(x,'Short')
        for name,d in [('Left',2),('Right',3),('Deep',5)]:
            torch.testing.assert_close(layer.hidden(x,name),base+d)
        g, = torch.autograd.grad(layer.hidden(x,'Right').sum(),layer.size.weight)
        self.assertEqual(g[:,0].abs().sum(),0)
        self.assertTrue((g[:,1]>0).all())

    def test_three(self):
        x = torch.randn(6,4,28)
        depth = torch.tensor([2,3,4]*2)
        for kind in ('Tree','TreeLatest'):
            layer = example(kind)
            nn.init.normal_(layer.size.weight)
            for side in fit.NAMES:
                test = fit.route(layer,x,depth,side)
                for n,reference in enumerate((layer.terminal(x[:,2:]),fit.Three(layer,side).emit(x),
                                              layer.emit(x)),2):
                    self.assertTrue(torch.equal(test[depth==n],reference[depth==n]))

    def test_saved_counts(self):
        for k,v in [('TreeShort',[1,1]),('TreeLeftFlip',[1,2]),('TreeRightErase',[1,1]),
                    ('TreeRightSwap',[1,2]),('TreeFirstSwap',[2,2]),('TreeLatest',[2,2]),
                    ('TreeBrokenLeft',[2,1])]:
            self.assertEqual(audit507.root_counts(k),v)

    def test_decisions(self):
        score.checks()


if __name__=='__main__':
    unittest.main()
