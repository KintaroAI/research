"""F360 synthetic geometry, lexical costs and decisions. Include inherited F352 tests."""
import unittest
import numpy as np

import audit360
import longrecall_panel as panel
import longrecall_probe as probe
import rare_index
from test_subword_storybank import StoryBank

eq = np.testing.assert_array_equal


class Long(unittest.TestCase):
    def test_gap(self):
        active = np.arange(288)[None,:]
        for g in panel.GAPS:
            x = panel.headers(active,g)
            eq(x.shape,(1,64))
            eq(x[0,-1]+1+g,160)
            self.assertFalse(np.isin(x,active[:,160:]).any())
        with self.assertRaises(AssertionError):
            panel.headers(active,64)

    def test_roles(self):
        rng = np.random.default_rng(3605)
        for n,plan in panel.assignments(False).items():
            y,a,b = probe.visibility(plan)
            eq(len(y),3072)
            for x,ref in zip((y,a,b),audit360.assignment(plan,n,rng),strict=True):
                eq(x,ref)
            eq(set(plan['bank'][0]) & set(plan['bank'][1]),set(range(1536,n+768)))
            q = plan['query'].ravel()
            eq(q[a],q[b])
        self.assertEqual(len(probe.visibility(panel.assignments(True)[384])[0]),512)

    def test_canonical_reservation(self):
        x = np.arange(288,dtype='<u2')
        active = [({'doc':'active'},x),({'doc':'another'},x.copy())]
        back = [({'doc':'active'}, x[:64]+1),({'doc':'copy'},x[64:128]),
                ({'doc':'valid'},x[:64]+500)]
        a,b = panel.separate(active,back)
        self.assertEqual([r['doc'] for r,_ in a],['active'])
        self.assertEqual([r['doc'] for r,_ in b],['valid'])

    def test_training_exclusion(self):
        x = np.arange(288*6,dtype='<u2').reshape(6,288)
        train = np.concatenate([x[0,:64],x[1,64:128],x[2,96:160],
                                x[3,160:256],x[4,160:]])
        a,b,stats = panel.extract(list(enumerate(x)),[(2,x[2,96:160]),(5,x[5,:64])],
                                  train,np.ones(10000))
        self.assertEqual([i for i,_ in a],[5])
        self.assertEqual([i for i,_ in b],[5])
        self.assertEqual(stats['query'],2)
        self.assertEqual(stats['continuation'],1)

    def test_keys_preserve_order_and_large_ids(self):
        letters = rare_index.alphabet([b'.',b'a',b'no',b'33'])
        self.assertEqual(rare_index.events([0,1,2,3,0],letters),{1,2,10001,20002,30003})
        both = rare_index.events(np.array([9999,9999],dtype='<u2'),[True]*10000)
        self.assertEqual(both,{9999,100009999})

    def test_posting_limit(self):
        x = np.ones((384,64),dtype='<u2')
        rare = rare_index.Rare(x,[False,True])
        result,details = rare.lookup([1,1])
        self.assertEqual(result,[0,1,2,3])
        self.assertEqual(details,(2,2,18,9,0))
        empty,stats = rare.lookup([0])
        self.assertEqual(empty,[0,1,2,3])
        self.assertEqual(stats,(0,0,0,0,4))

    def test_direct_match(self):
        rng = np.random.default_rng(7)
        x = rng.integers(500,size=(384,64))
        q = rng.integers(500,size=(64,96))
        letters = [j%4!=1 for j in range(500)]
        model = rare_index.Rare(x,letters)
        a,b = model.batch(q)
        aa,bb,info = audit360.lexical(x,q,letters)
        eq(a,aa)
        eq(b,bb)
        eq(model.info,info)
        self.assertTrue(b[:,2].max()<=144)
        eq(model.batch(x[:32])[0][:,0],np.arange(32))

    def test_duplicate_skip(self):
        a = np.array([[0,1,2,3],[0,1,2,3],[1,2,3,4]])
        b = np.array([[0,1,2,3],[3,2,1,0],[1,9,2,4]])
        eq(rare_index.mixed(a,b),[[0,1,2,3],[0,3,1,2],[1,2,9,3]])

    def test_decisions(self):
        self.assertEqual(probe.checks(),8)
        for keys in ([.01,.01,.01,.001],[.01,.005,0.,0.],[.01,.01,.01,.005]):
            summary = {k:dict(estimate=v,ci95=[v,v]) for k,v in zip(probe.REQUIRED,keys,strict=True)}
            self.assertEqual(probe.decision(summary),audit360.state(summary))


if __name__ == '__main__':
    unittest.main()
