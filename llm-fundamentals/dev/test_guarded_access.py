"""F112. Synthetic access, mixture, sampling, budget and veto tests."""
import unittest

import numpy as np

import guarded_score as g
from guarded_text import reject
from tree_text import SWAP


class Tests(unittest.TestCase):
    def setUp(self):
        self.raw = np.zeros((7,128,10))
        self.mask = np.tile([False,False,True,True],(7,1))
        self.raw[:,0,2:4] = 2*g.BITS
        self.raw[:,0,8] = np.array([0.,0.,1.,2.,3.,4.,5.])*g.BITS
        self.raw[0,1,2:4] = .01

    def test_strict_margins_and_ties(self):
        a,who,_ = g.policies(self.raw,self.mask,8)
        np.testing.assert_allclose(a[1:],[2,1,0,-1,-2,-3])
        np.testing.assert_array_equal(who['Original'],[2]*7)
        np.testing.assert_array_equal(who['Current'],[6]*7)
        np.testing.assert_array_equal(who['Guard'],[8,2,2,2,2,2,2])
        np.testing.assert_array_equal(who['Plain'],[8,8,8,2,2,2,2])
        np.testing.assert_array_equal(who['Loose'],[8,8,8,8,8,2,2])

    def test_retro_outside_pair_and_suffix_independence(self):
        a,who,bpc = g.policies(self.raw,self.mask,4)
        np.testing.assert_array_equal(who['Plain'],[4]*7)
        self.raw[:,32:,4] = g.BITS
        b,decisions,after = g.policies(self.raw,self.mask,4)
        np.testing.assert_array_equal(a,b)
        for k in who:
            np.testing.assert_array_equal(who[k],decisions[k])
        np.testing.assert_allclose(after['Plain']-bpc['Plain'],1)

    def test_mixture_reset(self):
        self.raw[:,32:,8] = g.BITS
        _,_,bpc = g.policies(self.raw,self.mask,8)
        np.testing.assert_allclose(bpc['Adaptive'],1/96)
        np.testing.assert_allclose(bpc['Half'],-np.log2(.75))

    def test_equal_first_target_and_posterior(self):
        p = np.array([[.9,.75,.99]])
        q = np.array([[.1,.25,.99]])
        half,adaptive = g.mix(-np.log(p),-np.log(q))
        np.testing.assert_allclose(np.exp(-half),[[.5,.5,.99]])
        np.testing.assert_allclose(np.exp(-adaptive),[[.5,.7,.99]])
        q[:,-1] = .005
        different = g.mix(-np.log(p),-np.log(q))[1]
        np.testing.assert_array_equal(adaptive[:,:-1],different[:,:-1])

    def test_mixture_bound_extreme(self):
        self.raw[:,32:,8] = 1.e4
        _,_,bpc = g.policies(self.raw,self.mask,8)
        np.testing.assert_allclose(bpc['Adaptive'],1/96)
        np.testing.assert_allclose(bpc['Half'],1)

    def test_nonfinite(self):
        self.raw[0,-1,0] = np.nan
        with self.assertRaises(AssertionError):
            g.policies(self.raw,self.mask,8)

    def test_costs(self):
        mask = self.mask[:2].copy()
        mask[0] = True
        self.assertEqual(g.budget('Alone',mask)['targets'],256)
        self.assertEqual(g.budget('Current',mask)['targets'],448)
        for m in ('Guard','Plain','Loose','Adaptive','Half'):
            bill = g.budget(m,mask)
            self.assertEqual(bill['table_bytes'],326592)
            self.assertEqual(bill['prefixes'],8)
            self.assertEqual(bill['weight_bytes'],5*4*562176)
            self.assertEqual(bill['targets'],768 if m in ('Adaptive','Half') else 512)

    def test_one_failure_vetoes(self):
        groups = {'S':dict(delta=-.2),'Gio':dict(delta=.03),'H':dict(delta=-.03,vs_current=.03)}
        self.assertTrue(g.criteria(groups)['passed'])
        for name,key,new in [('Gio','delta',.03001),('H','delta',-.02999),('H','vs_current',.03001)]:
            old = groups[name][key]
            groups[name][key] = new
            self.assertFalse(g.criteria(groups)['passed'])
            groups[name][key] = old

    def test_joint_gate_and_separate_consistency(self):
        def arm():
            return {k:g.criteria(r) | dict(groups=r) for k in g.RULES
                    for r in [dict(G=dict(delta=.02 if k=='Guard' else .025),
                                   H=dict(delta=-.04,vs_current=0,vs_plain=.02))]}
        cases = {o:{s:{p:arm() for p in g.SETS} for s in g.SOURCES} for o in ('SG','GS')}
        self.assertTrue(g.decision(cases)['primary'])
        self.assertFalse(g.decision(cases)['rescue'])
        self.assertTrue(g.decision(cases)['consistent'])
        cases['SG']['Most']['development']['Plain']['passed'] = False
        self.assertTrue(g.decision(cases)['rescue'])
        cases['GS']['Most']['fresh']['Guard']['groups']['G']['delta'] = .025
        self.assertFalse(g.decision(cases)['consistent'])
        cases['GS']['Most']['development']['Guard']['passed'] = False
        self.assertFalse(g.decision(cases)['primary'])
        self.assertFalse(g.decision(cases)['rescue'])

    def test_repeated_windows(self):
        row = np.random.default_rng(3).integers(97,123,129,dtype=np.uint8).tobytes()
        seen = set()
        self.assertEqual(reject(seen,b'a'*129,True),'within')
        self.assertEqual(reject(seen,row.replace(b'i',b'x').replace(b'o',b'y'),True),'pair')
        self.assertFalse(seen)
        self.assertIsNone(reject(seen,row,True))
        self.assertEqual(len(seen),164)
        self.assertEqual(reject(seen,row.translate(SWAP),False),'history_or_selected')
        self.assertEqual(reject(seen,row[-48:]+row[:81],False),'history_or_selected')

    def test_paired_interval(self):
        ids = {2:np.array([[0,0],[0,1],[1,1]])}
        np.testing.assert_allclose(g.interval(np.array([1.,3.]),ids),[1.05,2.95])

    def test_independent_replay(self):
        import verify_guarded as v
        rng = np.random.default_rng(163)
        raw = rng.random((30,128,10),dtype=np.float32)
        pools = [(0,1),(2,3),(0,1,2,3)]*10
        mask = np.array([[i in p for i in range(4)] for p in pools])
        for child in (6,7,8,9):
            advantage,who,bpc = g.policies(raw,mask,child)
            margin,choice,loss = v.replay(raw,pools,child)
            np.testing.assert_allclose(advantage,margin,atol=1e-12,rtol=0)
            np.testing.assert_array_equal(list(who.values()),choice)
            np.testing.assert_allclose(list(bpc.values()),loss,atol=1e-12,rtol=0)
