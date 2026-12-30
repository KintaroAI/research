"""F249. Geometry, actual query addresses, unchanged tails and decision boundaries."""
from unittest.mock import patch
import unittest

import numpy as np
import torch

import audit249
import path_length as study


class Length(unittest.TestCase):
    def test_selection(self):
        rows = [dict(page=i%16) for i in range(256)]
        ids = study.selected(rows)
        self.assertEqual(ids,sorted(set(ids)))
        self.assertEqual(ids,study.selected(rows))
        self.assertEqual(np.bincount(np.asarray(ids)%16).tolist(),[8]*16)

    def test_nested(self):
        report = np.random.default_rng(3).integers(256,size=920*8192,dtype='u1')
        ids = torch.zeros(136,2,2,8192,dtype=torch.uint8)
        r = dict(pair=['Amy','Sam'],first=4388,target=5201,start=4010,page=40)
        m1,x1,w1 = study.extension([r]*136,ids,report,16384)
        m2,x2,w2 = study.extension([r]*136,ids,report,32768)
        self.assertTrue(torch.equal(x2[:,:,:,-16384:],x1))
        self.assertTrue(torch.equal(w2[:,-16385:],w1))
        self.assertEqual(m1[0]['first']+16384,m2[0]['first'])
        self.assertEqual(m1[0]['target']-m1[0]['first'],813)
        self.assertEqual(x1[0,0,0,:8192].numpy().tobytes(),report[514*8192:515*8192].tobytes())
        self.assertEqual(w1[-1,-1],report[488*8192])

    def test_width_change(self):
        # A 64-block shift gives Recent one extra split for this specific history.
        r = dict(pair=['Tom','Sam'],target=4097,first=3264)
        self.assertEqual(min(study.widths(r)),2)
        self.assertEqual(min(study.widths(dict(r,target=12289,first=11456))),1)

    def test_eligibility(self):
        native = {s:dict(both=64,median=.01) for s in study.SEEDS}
        self.assertTrue(study.eligible(native))
        for bad in (dict(both=63,median=1),dict(both=128,median=0)):
            self.assertFalse(study.eligible(dict(native,**{'1461':bad})))

    def test_true_tail(self):
        # The model predicts the byte at p+1 from p. Earlier labels are never scored.
        def model(x):
            z = torch.zeros((*x.shape,4))
            return z.scatter_(-1,((x+1)%4)[...,None],4)
        with patch.object(torch.Tensor,'cuda',lambda x:x):
            text = (torch.arange(16385)%4).expand(4,-1).clone()
            a = study.loss(model,text,False)
            text[:,3] += 2
            np.testing.assert_allclose(a,study.loss(model,text,True),atol=1.e-12)
            text[:,-1] = (text[:,-1]+1)%4
            self.assertTrue((a<study.loss(model,text,True)).all())

    def test_late_name(self):
        rows = [dict(pair=['Amy','Sam'],target=29134,first=28101),
                dict(pair=['Mike','John'],target=25001,first=24000)]
        x = torch.zeros(2,2,2,32768,dtype=torch.uint8)
        def model(x):
            z = torch.zeros((*x.shape,2))
            z[:4,29133:29136,0] = 1
            z[4:,25000:25004,0] = 1
            return z
        with patch.object(torch.Tensor,'cuda',lambda x:x):
            a = study.name_scores(model,rows,x,False)
            b = study.name_scores(model,rows,x,True)
        np.testing.assert_allclose(a,b,atol=1e-12)
        np.testing.assert_allclose(a[:,0,0],-np.log2(1+np.exp(-1))*np.array([3,4]))

    def test_recount(self):
        def row(n,cost):
            scores = [[[1,0],[0,1]]]*n+[[[1,0],[1,0]]]*(128-n)
            return dict(scores=scores,both=n,median=1,windows=[cost]*32)
        rec = dict(Dense=row(120,.8),Recent=row(70,.79),Key4=row(96,.801))
        test = study.analyze(rec,list(range(114)))
        self.assertTrue(test['passed'])
        self.assertTrue(audit249.paired(rec['Key4'],rec['Recent'],test['vs']['Recent']))
        rec['Key4'] = row(95,.801)
        self.assertFalse(study.analyze(rec,list(range(114)))['passed'])


if __name__=='__main__':
    unittest.main()
