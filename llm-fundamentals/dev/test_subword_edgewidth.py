"""F477. Deterministic tests for edge precision, gradient isolation and scoring."""
import unittest
import numpy as np
import torch

import audit477
import bitmerge_fit as prior
import bitmerge_score
import edgewidth_fit as fit
import edgewidth_io as io
import edgewidth_score as score
from envelope_fit import Reader


class TestEdgeWidth(unittest.TestCase):
    def test_records(self):
        for w in (28,112):
            x = np.random.default_rng(1).uniform(-1,1,(20,2,w)).astype('f2')
            for soft in (True,False):
                a = x if soft else np.sign(x).astype('f4')
                b = io.pack(a,soft)
                self.assertEqual(len(b),20*(4*w if soft else w//4))
                np.testing.assert_array_equal(io.decode(b,20,w,soft),a,strict=True)
                with self.assertRaises(AssertionError):
                    io.decode(b[1:],20,w,soft)
                a[1,0,0] = np.nan
                with self.assertRaises(AssertionError):
                    io.pack(a,soft)
                x[1,0,0] = 1.

    def test_training(self):
        torch.manual_seed(1)
        leaf = Reader('JointBit',1.).requires_grad_(False)
        x = torch.randn(12,2,6,256)
        original = leaf.emit(x[:,1])
        shifted = torch.stack((x[:,0].roll(6,0),x[:,1]),1)
        for tag in [*fit.FITS,'Bit28','Direct']:
            torch.manual_seed(4695)
            m = fit.Pair(tag,leaf)
            self.assertTrue(torch.equal(original,m.emit(x)))
            if m.design=='Direct':
                torch.nn.init.normal_(m.extra.weight)
            else:
                torch.nn.init.normal_(m.parent[-1].weight,std=.01)
                if m.wide:
                    torch.nn.init.normal_(m.columns.weight,std=.05)
                children = m.leaf_codes(x)
                self.assertEqual(children.shape,(len(x),2,m.width))
                self.assertEqual(children.dtype,torch.float16 if m.soft else torch.float32)
                self.assertTrue(torch.equal(m.merge(children),m.emit(x)))
            if m.kind=='Latest':
                self.assertTrue(torch.equal(m.emit(x),m.emit(shifted)))
            if m.kind=='Broken':
                self.assertTrue(torch.equal(m.emit(x,True),m.emit(shifted)))
            inp = x.clone().requires_grad_()
            g, = torch.autograd.grad(m.emit(inp).sum(),inp)
            self.assertTrue(torch.isfinite(g).all())
            self.assertGreater(g[:,1].abs().sum(),0)
            self.assertEqual(bool(g[:,0].abs().sum()>0),m.kind!='Latest')

    def test_archive(self):
        torch.manual_seed(1)
        leaf = Reader('JointBit',1.).requires_grad_(False)
        x = torch.randn(16,2,6,256)
        for tag in ('Direct','Bit28'):
            a = prior.Encoder('Direct' if tag=='Direct' else 'Tree',leaf)
            b = fit.Pair(tag,leaf)
            for p in a.parameters():
                torch.nn.init.normal_(p,std=.1)
            b.load_state_dict(a.state_dict())
            self.assertTrue(torch.equal(a.emit(x),b.emit(x)))

    def test_outcomes(self):
        score.checks()
        def v(num):
            return np.full((64,8),float(num))
        x = {k:v(3.5) for k in ('Original','Raw16','Raw62','RawSwap2','RawSwap4','Huffman')}
        x.update(Raw110=v(3.),Raw206=v(2.))
        for k,c in zip(fit.DESIGNS,[3.22,3.10,3.20,3.10,3.10],strict=True):
            x[k] = v(c)
            for suffix in ('Latest','Broken','Swap','Signs'):
                x[k+suffix] = v(3.6)
        old = np.broadcast_to(np.arange(8)<4,(64,8))
        tags = {'old':old,'new':~old}
        raw = bitmerge_score.qualify(x,{'2':tags,'4':tags})['2']
        report = score.assess(x,tags)
        audit477.verify(x,tags,report,raw)
        self.assertEqual(report['approach'],dict(Bit112='success',Soft112='success',Soft28='negative'))
        self.assertEqual(score.combine(dict(base=report,other=report))['decision'],'success')


if __name__=='__main__':
    unittest.main()
