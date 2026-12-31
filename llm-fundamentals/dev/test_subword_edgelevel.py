"""F487. Shared merge gradients, exact Q4, causal interventions and retention."""
import unittest

import numpy as np
import torch

import audit487
import edgelevel_fit as fit
import edgelevel_io as io
import edgelevel_score as score
from edgepack_wire import pack,decode
from edgewidth_fit import Pair
from envelope_fit import Reader


class TestDepth(unittest.TestCase):
    def test_round(self):
        x = np.arange(0,2**16,dtype='u2').view('f2')
        x = np.resize(x[np.isfinite(x)&(np.abs(x)<=1)],(1200,2,28))
        stored = decode(pack(x,4),len(x),4)
        z = torch.tensor(x,dtype=torch.float32,requires_grad=True)
        code = fit.quantize(z)
        np.testing.assert_array_equal(stored,code.detach().numpy(),strict=True)
        code.sum().backward()
        self.assertTrue(torch.equal(z.grad,torch.ones_like(z)))

    def test_tied(self):
        torch.manual_seed(1)
        start = Pair('Soft28',Reader('JointBit',1.))
        torch.nn.init.normal_(start.parent[-1].weight,std=.02)
        x = fit.quantize(torch.rand(16,4,28)*2-1)
        for label in ('Frozen',*fit.FITS):
            layer = fit.Merge(label,start)
            self.assertTrue(torch.equal(layer.terminal(x[:,2:]),start.merge(x[:,2:])))
            if label.startswith('Direct'):
                self.assertTrue(torch.equal(layer.emit(x),layer.terminal(x[:,2:])))
                torch.nn.init.normal_(layer.extra.weight,std=.02)
            acts = []
            hook = layer.parent[0].register_forward_pre_hook(lambda _,a:acts.append(a))
            bank = x.float().requires_grad_()
            code = layer.emit(bank)
            hook.remove()
            self.assertEqual(len(acts),3 if label=='Frozen' or label.startswith('Tree') else 1)
            grad, = torch.autograd.grad(code.sum(),bank)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertEqual(bool(grad[:,:2].abs().sum()==0),label=='Short' or label.endswith('Latest'))
            if label.endswith('Broken'):
                self.assertTrue(torch.equal(layer.emit(bank,True),layer.emit(io.change(bank,'PairSwap'))))
            if label.endswith('Latest'):
                self.assertTrue(torch.equal(layer.emit(bank),layer.emit(io.change(bank,'PairSwap'))))

    def test_names(self):
        x = torch.arange(8*4*28).reshape(8,4,28)
        for tag in ('PairSwap','FirstSwap','Reverse'):
            altered = io.change(x,tag)
            self.assertTrue(torch.equal(x,io.change(altered,tag)))
            self.assertTrue(torch.equal(x[:,2:],altered[:,2:]))
        self.assertTrue(torch.equal(io.change(x,'FirstSwap')[:,1],x[:,1]))
        self.assertTrue(torch.equal(io.change(x,'FirstSwap')[:4,0],x[4:,0]))

    def test_groups(self):
        r = np.zeros((4,214),int)
        r[0,[2,3,49,60,106]] = [1,2,3,2,4]
        r[0,206:] = [1,1,2,3,4,5,6,7]
        r[2,1] = 3
        alpha = np.ones(8,bool)
        freq = np.ones(8)
        masks = score.groups(r,alpha,freq)
        regenerated = audit487.masks(r,[b'a']*8,freq)
        for k in masks:
            np.testing.assert_array_equal(masks[k],regenerated[k])
        self.assertEqual(masks['old'].sum(),2)
        self.assertEqual(masks['first'].sum(),1)

    def test_verdict(self):
        score.checks()
        def value(n):
            return np.full((128,8),float(n))
        tags = {k:np.broadcast_to(np.arange(8)%3==j,(128,8))
                for j,k in enumerate(('old','first','new'))}
        x = {k:value(4) for k in ('Raw110','Raw158','RawPairSwap','RawFirstSwap')}
        x.update(Raw206=value(2.),Raw16=value(5.),Short=value(3.8))
        for k in ('Frozen','Tree','Direct'):
            for suffix in ('Latest','Broken','Short','PairSwap','FirstSwap','Reverse'):
                x[k+suffix] = value(3.8)
            x[k] = value(3.5)
        x['TreeShort'] = value(3.82)
        x['DirectBroken'] = x['Direct']
        controls = score.qualify(x,tags)
        report = score.assess(x,tags)
        audit487.verify(x,tags,report,controls)
        self.assertEqual(report['retained']['Tree'],'negative')
        self.assertEqual(report['use'],dict(Tree='success',Direct='negative'))
        self.assertEqual(score.combine(dict.fromkeys(('base','other','novel'),report))['direct'],'unqualified')


if __name__=='__main__':
    unittest.main()
