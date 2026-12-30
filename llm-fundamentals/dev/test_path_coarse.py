"""Test F246 original fidelity, growing depth, budgets and controls."""
import unittest

import numpy as np
import torch

import audit236
import audit246
import path_coarse as study


class Tests(unittest.TestCase):
    def test_width_and_exact_region(self):
        for p in study.previous.PAGES:
            row = dict(first=p*128-803,target=p*128+1,pair=['Lily','Lucy'])
            for factor in study.FACTORS:
                audit246.layout(row,factor,study.ranges)
                old = study.path.ranges(p*128)
                if factor==1:
                    a,l = study.ranges(p*128,1)
                    np.testing.assert_array_equal(old[0],a)
                    np.testing.assert_array_equal(old[1],l)
        with self.assertRaises(ValueError):
            study.ranges(4096,3)

    def test_reference_scores_and_full_dots(self):
        z = torch.randn(1,8192,4,3,64)
        qs = [4096,7800]
        old = study.path.Archive(z,[0,0],qs)
        bank = study.Bank(z,[0,0],qs)
        for f in study.FACTORS:
            bank.start(f)
            counts = {}
            for name,(y,a,l),choices in bank.policies():
                counts[name] = (l>=0).sum(1)
                if f==1:
                    ref = (study.previous.fidelity.shifted4(old) if name=='Shift4'
                           else old.read('Shift' if name=='Shift32' else name))
                    for x,exp in zip((y,a,l),ref):
                        torch.testing.assert_close(x,exp,rtol=0,atol=0)
                ref = audit236.direct(z[0].numpy(),qs[0],a[:4].numpy(),l[:4].numpy())
                np.testing.assert_allclose(y[0].numpy(),ref,rtol=0,atol=.0001)
            for k in ('4','32'):
                self.assertTrue(torch.equal(counts['Shift'+k],counts['Key'+k]))

    def test_finest_subnodes_accessible(self):
        z = torch.randn(1,8192,4,3,64)
        bank = study.Bank(z,[0],[7777])
        bank.start(16)
        # Give a query one very strong match in the deepest starting group.
        z[0,7777,:,0] = 1
        z[0,0,:,1] = 1000
        bank = study.Bank(z,[0],[7777])
        bank.start(16)
        chosen,_ = bank.choices(4)
        _,a,l = bank.open(chosen)
        self.assertTrue(((a==0)&(l==0)).any(1).all())

    def test_primary_distinct_from_rescue(self):
        data = {s:{str(f):{'Key4':{'passed':f<=4},'Key32':{'passed':f==8}}
                for f in study.FACTORS} for s in study.scatter.SEEDS}
        result = study.summary(data)
        self.assertEqual((result['decision'],result['deepest'],result['rescue']),('success',4,['8']))
        data['1461']['2']['Key4']['passed']=False
        self.assertEqual(study.summary(data)['decision'],'negative')
        self.assertEqual(study.summary(data)['deepest'],1)


if __name__=='__main__':
    unittest.main()
