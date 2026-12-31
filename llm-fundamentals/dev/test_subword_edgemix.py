"""F491. Schedules, gradient isolation, untrained shape packets and practical decisions."""
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import audit491
import edgemix_fit as fit
import edgemix_io as io
import edgemix_score as score
from edgelevel_fit import Merge,quantize
from edgewidth_fit import Pair
from envelope_fit import Reader


class TestMix(unittest.TestCase):
    def test_schedules(self):
        masks = fit.masks()
        audit491.schedules(masks,{k:sha256(x).hexdigest() for k,x in masks.items()})
        self.assertEqual(int(masks['Quarter'].sum()),262144)

    def test_mixture(self):
        torch.manual_seed(1)
        source = Pair('Soft28',Reader('JointBit',1.))
        torch.nn.init.normal_(source.parent[-1].weight,std=.02)
        x = quantize(torch.rand(24,4,28)*2-1).float().requires_grad_()
        mask = torch.arange(len(x))%3==0
        for label in ('Tree','TreeLatest','TreeBroken'):
            model = Merge(label,source)
            states = []
            hook = model.parent[0].register_forward_pre_hook(lambda _,a:states.append(a))
            z = fit.mixed(model,x,mask)
            hook.remove()
            self.assertEqual(len(states),3)
            a = model.emit(x,label=='TreeBroken')
            b = model.terminal(x[:,2:])
            self.assertTrue(torch.equal(z,torch.where(mask[:,None],b,a)))
            grad, = torch.autograd.grad(z.sum(),x)
            self.assertEqual(grad[mask,:2].abs().sum(),0)
            self.assertTrue(grad[mask,2:].abs().sum()>0)
            self.assertEqual(bool(grad[~mask,:2].abs().sum()>0),label!='TreeLatest')

    def test_shapes(self):
        with tempfile.TemporaryDirectory() as tmp:
            x = torch.linspace(-1.,1.,28*20,dtype=torch.float16).view(20,28)
            path = Path(tmp)/'wire'
            code,record = io.send(path,x,False)
            self.assertEqual(record['size'],280)
            self.assertTrue(torch.equal(code,io.send(path,x,True)[0]))
        leaves = torch.randn(12,3,28)
        altered = io.intervene(leaves)
        self.assertTrue(torch.equal(altered[:,1:],leaves[:,1:]))
        self.assertTrue(torch.equal(altered[:6,0],leaves[6:,0]))
        self.assertTrue(torch.equal(io.intervene(altered),leaves))

    def test_earlier(self):
        rows = np.zeros((4,214),int)
        rows[0,[3,48,52,65,98]] = [1,1,2,3,3]
        rows[0,206:] = [1,2,3,4,5,6,1,7]
        rows[2,76] = 2
        f = np.ones(8,int)
        earlier = score.earlier(rows,np.ones_like(f,bool),f)
        self.assertEqual(earlier.sum(),1)
        self.assertTrue(earlier[0,0])
        np.testing.assert_array_equal(earlier,audit491.earlier(rows,[b'a']*8,f))

    def test_comparison(self):
        score.checks()
        def v(x):
            return np.full((160,8),float(x))
        tags = {k:np.broadcast_to(np.arange(8)%4==j,(160,8))
                for j,k in enumerate(('old','first','new','earlier'))}
        x = {k:v(4.2) for k in ('Raw110','RawBSwap','Short','TreeShort','OmitTreeShort','FrozenShort')}
        x.update(Raw158=v(3.),Tree=v(3.4),Direct=v(3.4),OmitTree=v(3.6))
        for k in fit.RATIOS:
            for suffix in ('PairSwap','FirstSwap','Latest','Broken'):
                x[k+'Tree'+suffix] = v(4.5)
            x[k+'TreeShort'] = v(3.8)
            x[k+'Tree'] = v(3.4)
        x['HalfTreeShort'] = v(4.3)
        for model in score.TEMP:
            for side in score.BOTH:
                x[model+side] = v(3.6)
                x[model+side+'Swap'] = v(3.9)
        r = score.assess(x,tags)
        ctl = score.qualify(x,tags['earlier'])
        audit491.verify(x,tags,ctl,r)
        result = score.combine(dict.fromkeys(('base','other','novel'),r))
        self.assertEqual(result['decision'],'success')
        self.assertEqual(result['mixed']['Half']['joint'],'negative')
        self.assertEqual(set(result['transfer'].values()),{'success'})


if __name__=='__main__':
    unittest.main()
