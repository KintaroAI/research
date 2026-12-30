"""F385. Synthetic end-to-end checks before reading noun scores."""
import unittest

import numpy as np

import alias_schedule as design
import fusion_probe as probe
import audit385


class Tests(unittest.TestCase):
    def test_known(self):
        probe.controls()

    def test_invariance(self):
        rng=np.random.default_rng(46)
        x,y=rng.normal(size=(2,32,8))
        v,_,low=probe.combine(x,y)
        w,_,other=probe.combine(3*x-7,10*y+90)
        np.testing.assert_allclose(v,w,atol=1e-12)
        np.testing.assert_array_equal(low,other)

    def test_wiring(self):
        rng=np.random.default_rng(102)
        u=probe.base.unit(rng.normal(size=(16,20)))
        sim=rng.normal(size=(32,16))
        tree=probe.branch.hierarchy(u)
        p=probe.branch.placements()[0]
        got=probe.branch.route(sim,tree,p)
        check=audit385.routing(tree,u,sim,p)
        np.testing.assert_array_equal(got,check)

    def test_boot_and_scores(self):
        rng=np.random.default_rng(3850)
        t=design.schedule()
        draws=design.evidence()['selected']
        z=dict(key=rng.normal(size=(24,64,16)),hidden=rng.integers(0,512,size=(24,64,16)))
        p=probe.branch.placements()
        report,observed,samples=probe.measure(z,t,p,draws,4)
        audit385.recount(report,t,observed,samples,draws)
        first=report['views']
        for k in ('Fusion','Switch'):
            expected=first[k]['rate']-max(first[b]['rate'] for b in ('Paired','TFIDF'))
            self.assertEqual(expected,report[k]['lead'])


if __name__=='__main__':
    unittest.main()
