"""F114. Synthetic tests of causality, reversal, scheduling, cost and gate arithmetic."""
import copy
import unittest

import numpy as np

import commitment_score as c


class Tests(unittest.TestCase):
    def setUp(self):
        self.a,self.b = np.zeros((2,4,96))
        self.a[0,:8] = c.BIT
        self.b[1,:8] = c.BIT
        self.a[2,95] = 8*c.BIT
        self.a[3,:7] = c.BIT

    def test_first_crossing_including_exact_tie_to_cutoff(self):
        d,g,m = c.stopping(self.a,self.b)
        np.testing.assert_array_equal(d,[8,8,96,96])
        loss,who,wrong = c.commit(self.a,self.b,m,g,d)
        np.testing.assert_array_equal(who,[1,0,2,2])
        np.testing.assert_array_equal(wrong,False)
        np.testing.assert_allclose(loss,m.mean(1)/c.BIT)

    def test_crossing_target_uses_mixture(self):
        self.a[0,:] = c.BIT
        self.b[0,8:] = 3*c.BIT
        d,g,m = c.stopping(self.a,self.b)
        loss,w,bad = c.commit(self.a,self.b,m,g,d)
        self.assertEqual(w[0],1)
        self.assertTrue(bad[0])
        first = 1-np.log2(1+2.**-8)
        self.assertAlmostEqual(loss[0],(first+88*3)/96)
        reverse,r,other = c.commit(self.a,self.b,m,g,d,True)
        self.assertEqual(r[0],0)
        self.assertFalse(other[0])
        self.assertAlmostEqual(reverse[0],(first+88)/96)

    def test_suffix_cannot_change_choice(self):
        d,g,m = c.stopping(self.a,self.b)
        who = c.commit(self.a,self.b,m,g,d)[1]
        self.b[0,8:] = 1.e4
        self.a[1,8:] = 1.e4
        d2,g2,m2 = c.stopping(self.a,self.b)
        who2 = c.commit(self.a,self.b,m2,g2,d2)[1]
        np.testing.assert_array_equal(d2,d)
        np.testing.assert_array_equal(who2,who)
        np.testing.assert_array_equal(m2[:,:8],m[:,:8])

    def test_fixed_tie_and_late_choice(self):
        self.a[2,24] = 12.
        _,g,m = c.stopping(self.a,self.b)
        whom = lambda day:c.commit(self.a,self.b,m,g,np.full(4,day))[1][2]
        self.assertEqual(whom(24),0)
        self.assertEqual(whom(25),1)

    def test_adaptive_matches_whole_expert_formula(self):
        rng = np.random.default_rng(2949)
        a,b = rng.random((2,50,96))
        d,g,m = c.stopping(a,b)
        loss,w,bad = c.commit(a,b,m,g,np.full(50,96))
        np.testing.assert_array_equal(w,2)
        np.testing.assert_array_equal(bad,False)
        np.testing.assert_allclose(loss,(c.BIT-np.logaddexp(-a.sum(1),-b.sum(1)))/(96*c.BIT))

    def test_schedule_recycles_only_development_durations(self):
        pilot = np.tile([4,25],1536)
        n,rand = c.schedule(pilot,'SG','Most',7000)
        self.assertEqual(n,15)
        other = c.schedule(pilot,'SG','Least',7000)[1]
        self.assertFalse(np.array_equal(rand,other))
        for start in (0,3072):
            np.testing.assert_array_equal(np.sort(rand[start:start+3072]),np.sort(pilot))
        np.testing.assert_array_equal(rand,c.schedule(pilot,'SG','Most',7000)[1])

    def test_cost_conventions(self):
        k = np.array([2,4])
        d = np.array([8,96])
        bill = c.cost('Odds',k,d)
        self.assertEqual(bill['prefixes'],8)
        self.assertEqual(bill['cached'],256+192+104)
        self.assertEqual(bill['reread'],bill['cached']+128)
        self.assertEqual(bill['uncached'],256+3*sum(range(33,129))+sum(range(33,41)))
        zero = np.zeros(2,int)
        self.assertEqual(c.cost('Original',k,zero)['cached'],192+192)
        self.assertEqual(c.cost('Guard',k,zero)['reread'],256+256)
        self.assertEqual(c.cost('Adaptive',k,d*0+96)['reread'],256+512)

    def test_invalid_inputs_and_durations(self):
        with self.assertRaises(AssertionError):
            c.stopping(self.a,self.b+np.nan)
        d,g,m = c.stopping(self.a,self.b)
        for bad in (0,97):
            with self.assertRaises(AssertionError):
                c.commit(self.a,self.b,m,g,np.full(4,bad))
        with self.assertRaises(AssertionError):
            c.cost('Guard',np.array([2]),np.array([1]))

    def test_probe_and_compute_gates(self):
        bpc = np.array([0.,.5])
        base = {'Original':np.array([0.,1.]),'Current':bpc,'Adaptive':bpc,'Alone':bpc}
        def check(x,days=48):
            return c.record('Fixed',np.array([2,2]),np.full(2,days),np.zeros(2),
                            np.zeros(2,bool),np.array([x,.5]),base,dict(S=1,H=1),None)
        self.assertTrue(check(.01)['passed'])
        self.assertFalse(check(.01001)['passed'])
        self.assertFalse(check(.0,49)['passed'])
        self.assertFalse(check(.03001)['checks']['retain'])

    def test_primary_and_timing_are_separate(self):
        cases = {}
        for o in ('SG','GS'):
            cases[o] = {}
            for arm in ('Most','Least'):
                methods = {m:dict(mean=18,passed=True,worst='S',groups={
                    'S':dict(vs_adaptive=.01 if m!='Odds' else 0)}) for m in (*c.BASES,*c.DUAL)}
                cases[o][arm] = dict(sets={k:copy.deepcopy(methods) for k in c.SETS})
        self.assertTrue(c.decision(cases)['primary'] and c.decision(cases)['timing'])
        cases['GS']['Most']['sets']['new']['Random']['mean']=21
        self.assertFalse(c.decision(cases)['timing'])
        cases['GS']['Most']['sets']['prior']['Odds']['passed']=False
        self.assertFalse(c.decision(cases)['primary'])
