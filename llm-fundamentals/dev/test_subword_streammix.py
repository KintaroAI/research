"""F395. Synthetic checks for causality, bounds, assignment and paired comparisons."""
import unittest
import numpy as np

import audit395
import streammix_probe as probe

eq = np.testing.assert_array_equal


class StreamMix(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3952)

    def data(self):
        n = 64
        d = {'suffix':self.rng.uniform(.5,10,size=(n,32))}
        for tag in probe.ROUTES:
            force = d[tag+'-forced'] = self.rng.uniform(.5,10,size=(n,32))
            use = d[tag+'-accept'] = self.rng.random(n)>.5
            d[tag+'-direct'] = np.where(use[:,None],force,d['suffix'])
        return d

    def test_controls(self):
        probe.old.controls()
        self.assertEqual(probe.tests(),7)

    def test_oracle(self):
        d = self.data()
        result = probe.replay(d,False)
        for tag in probe.ROUTES:
            oracle = audit395.policies(d['suffix'],d[tag+'-forced'],d[tag+'-accept'])
            for k,(score,w) in oracle.items():
                key = tag+k
                audit395.near(result[key],score)
                audit395.near(result['w'+key],w[:,:-1])
                audit395.near(result['post'+key],w[:,-1])

    def test_future_and_reset(self):
        d = self.data()
        first = probe.replay(d,False)
        shuffled = probe.replay({k:v[::-1] for k,v in d.items()},False)
        for k,v in first.items():
            eq(v,shuffled[k][::-1])
        for tag in probe.ROUTES:
            d[tag+'-forced'][:,22:] += 12.
            d[tag+'-direct'][:,22:] += 12.*d[tag+'-accept'][:,None]
        altered = probe.replay(d,False)
        for tag in probe.ROUTES:
            for method in probe.POLICIES:
                k = tag+method
                eq(first[k][:,:22],altered[k][:,:22])
                eq(first['w'+k][:,:23],altered['w'+k][:,:23])

    def test_regret(self):
        a = np.zeros((2,32))
        b = np.full_like(a,8.)
        accept = np.array([True,False])
        cost,_ = probe.old.mix(a,b,accept,'Soft')
        audit395.near(cost.sum(1),[2.,np.log2(16/15)])

    def test_malformed_hard_trace(self):
        d = self.data()
        d['Rare-direct'][1,3] += .001
        with self.assertRaises(AssertionError):
            probe.replay(d,True)

    def test_grouping(self):
        q = np.tile(np.arange(3840),6)
        x = dict(query=q,gap=np.repeat(probe.GAPS,7680),
                 missing=np.tile(np.repeat([False,True],3840),3),delay=q%2*2,suffix=q/37.)
        order = self.rng.permutation(len(q))
        waves = [{k:v[ix] for k,v in x.items()} for ix in np.split(order,18)]
        a = probe.order(waves)
        eq(a['query'][1,0],np.arange(3840))
        waves[0]['query'][0] = -1
        with self.assertRaises(AssertionError):
            probe.order(waves)


if __name__=='__main__':
    unittest.main()
