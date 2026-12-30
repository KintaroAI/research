"""F382. Runtime reassignment, hard negatives, aliases and conditional uncertainty."""
import unittest

import numpy as np
import alias_lookup as probe
import alias_schedule as panel
import alias_stats as stats
import audit382


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t=panel.schedule()

    def test_schedule(self):
        panel.qualify(self.t)
        audit382.design(self.t)

    def test_lookups(self):
        probe.controls(self.t)

    def test_no_query_centering(self):
        x=np.random.default_rng(1).normal(size=(64,20))
        args=[self.t[k][0,0] for k in ('support','query','addresses')]
        before=probe.address(x,*args)
        x[args[1][1:]]*=1000
        after=probe.address(x,*args)
        for a,b in zip(before,after):
            np.testing.assert_array_equal(a[0],b[0])

    def test_idf(self):
        ids=np.tile(np.array([1,2,1,3]),(64,1))
        rows=self.t['support'][0,0]
        ids[rows[:3],3]=4
        x=probe.text_counts(ids,rows)
        self.assertEqual(x[0,1],2.)
        self.assertAlmostEqual(x[rows[2],4],1+np.log(17/4))
        ids[32:,0]=4
        np.testing.assert_array_equal(x[rows],probe.text_counts(ids,rows)[rows])

    def test_margins(self):
        x=np.zeros((1,32,8))
        x[0,:,0]=np.arange(32)[::-1]%20
        y=probe.difficulty(x)
        self.assertEqual(y.sum(),11)
        x*=0
        np.testing.assert_array_equal(probe.difficulty(x)[0],np.arange(32)<11)

    def test_thresholds(self):
        stats.controls(self.t,panel.evidence(draws=10))

    def test_resampling(self):
        z={}
        rng=np.random.default_rng(80)
        for k in ('Paired',*probe.BASE):
            p=rng.integers(8,size=(12,2,32))
            z[k+'-pred']=p
            z[k+'-hit']=p==self.t['expected']
        evidence=panel.evidence()
        a,b=stats.analyze(self.t,z,evidence)
        audit382.resampling(self.t,z,evidence,b,a)

    def test_product(self):
        x=np.ones((12,2,32),bool)
        x[:6,0]=False
        x[6:,1]=False
        low=np.zeros_like(x)
        low[:,:,:11]=True
        result=probe.performance(x,x*False,low)
        for v in result.values():
            self.assertEqual(v['product'],.25)
            self.assertEqual(v['joint'],0.)


if __name__=='__main__':
    unittest.main()
