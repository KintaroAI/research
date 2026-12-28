"""F130. Strict thresholds, inclusive windows and no future access."""
import unittest
import numpy as np
import rare_passages as r
from verify_rare_passages import reconstruct


class Alerts(unittest.TestCase):
    def test_start(self):
        s=np.zeros((400,2))
        s[256:260]=1.
        y=r.flag(s)
        self.assertEqual({k:np.flatnonzero(v)[0]+1 for k,v in y.items()},
                         dict(Suffix=257,Both=257,Twice=258,Four=260,Mean=288))

    def test_passage(self):
        a=np.ones((310,2))
        a[256,0]=3.
        a[257,1]=5.
        y=r.flag(a)
        self.assertTrue(y['Suffix'][257])
        self.assertFalse(y['Both'].any())

    def test_limit(self):
        a=np.zeros(150)
        a[0]=a[127]=1
        self.assertEqual(r.recent(a)[127],2)
        self.assertEqual(r.recent(a)[128],1)
        self.assertEqual(r.recent(a)[126],1)

    def test_past(self):
        g=np.random.default_rng(70)
        a=g.random((980,128)).astype(np.float32)
        a[308:313,:]*=1.3
        truth,_=reconstruct(a)
        jammed=a.copy()
        jammed[619:]*=90
        baseline=r.flag(r.losses(a))
        for k,v in r.flag(r.losses(jammed)).items():
            np.testing.assert_array_equal(baseline[k][:619],v[:619])
            self.assertEqual((np.flatnonzero(baseline[k])+1).tolist(),truth[k])

    def test_early(self):
        hits={rule:10 for rule in r.RULES}
        v=r.compare({'a':dict(offset=10,hits=hits,delays=dict.fromkeys(hits,0))})
        self.assertIsNone(v['chosen'])
        self.assertEqual(v['criteria']['Both']['unsafe'],['a'])
