import unittest
import numpy as np
import matched_writing as m


class TestWriting(unittest.TestCase):
    def test_joint_schedule(self):
        for pair in m.PAIRS:
            for key in pair:
                self.assertEqual(list(m.schedule(key)),[x for x in m.schedule(pair) if x[0]==key])

    def test_proxy_and_selector(self):
        t={'S':m.table(b'a lot of little words'),'G':m.table(b'fewer long terms')}
        for k in t:
            np.testing.assert_allclose(np.exp2(-t[k]).sum(axis=1),1.)
        raw=b'a sleepy little dog ate dinner'
        i=10
        a=m.proxy(raw,'SG',t)
        b=m.proxy(raw[:i]+bytes(len(raw)-i),'SG',t)
        np.testing.assert_array_equal(a[:i+1],b[:i+1])
        self.assertEqual(a[0],.5)
        rng=np.random.default_rng(1)
        x=rng.uniform(0,5,(len(raw),2))
        y=x.copy()
        y[i:]=4
        v,w=m.selectors(x,a,x[:,0])
        _,z=m.selectors(y,b,y[:,0])
        np.testing.assert_array_equal(w[:i+1],z[:i+1])
        np.testing.assert_allclose(np.exp2(-v['mixture']),np.exp2(-x[:,0])*(1-w)+np.exp2(-x[:,1])*w)

    def test_gate(self):
        s={'joint':[1,2,1.5],'half':[1.1,2.,1.55],'mixture':[.9,2.02,1.46]}
        rows={'512-0':{'scores':s},'512-1':{'scores':s}}
        self.assertTrue(m.gate(rows))
        s['mixture']=[.8,2.04,1.42]
        self.assertFalse(m.gate(rows))
