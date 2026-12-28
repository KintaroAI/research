"""F116. Causal decisions, releases, controls, accounting, and cached inference."""
import unittest

import numpy as np
import torch
from torch.nn import functional as F

import agreement_stream as live
import prefix_agreement as a


class Decisions(unittest.TestCase):
    def test_distinct_evidence(self):
        lead = np.zeros((6,96))
        lead[:2,2] = 8
        lead[:2,13] = -8
        lead[2:4,3] = -10
        lead[2:4,95] = 99
        lead[4:,6] = 7.9999
        d = a.agreement(np.array([True,False]*3),lead)
        np.testing.assert_array_equal(d,[3,14,96,4,96,96])

    def test_cannot_choose_using_future(self):
        x = np.full((2,96),8.)
        winner = np.full(2,True)
        first = a.agreement(winner,x)
        x[0,1:] *= -100
        np.testing.assert_array_equal(first,a.agreement(winner,x))

    def test_controls_match_development_expectation(self):
        old = np.tile([12,20],1536)
        new = np.tile([24,36],1536)
        clock,p,hold = a.controls(old,new,'SG','Most',10000)
        self.assertEqual(clock,30)
        self.assertAlmostEqual(p*96+(1-p)*old.mean(),new.mean())
        np.testing.assert_array_equal(hold,a.controls(old,new,'SG','Most',10000)[2])
        self.assertFalse(np.array_equal(hold,a.controls(old,new,'GS','Most',10000)[2]))
        self.assertTrue(a.controls(old,new*0+96,'SG','Most',50)[2].all())
        self.assertFalse(a.controls(new,new,'SG','Most',50)[2].any())

    def test_no_work_available(self):
        pilot = np.full(3072,96)
        n,p,hold = a.controls(pilot,pilot,'GS','Least',100)
        self.assertEqual(n,96)
        self.assertEqual(p,0.)
        self.assertFalse(hold.any())

    def test_release_contributions(self):
        d = np.array([4,5,11,19,96])
        x = a.explain(np.array([4,5,7,9,11]),d,np.array([0,1,0,1,2]),
                      np.array([True,True,False,True,False]),np.array([1.,2.,3.,4.,0.]))
        self.assertEqual(x['first_copy_lost']['n'],1)
        self.assertEqual(x['later_original_kept']['n'],1)
        self.assertAlmostEqual(x['later_copy_lost']['contribution'],.8)
        self.assertEqual(x['no_release']['n'],1)
        self.assertAlmostEqual(sum(v['contribution'] for v in x.values()),2.)

    def test_durations_include_observation_and_cost(self):
        old = np.full((1,96),8*a.c.BIT)
        extra = np.zeros((1,96))
        first,lead,mix = a.c.stopping(old,extra)
        d = a.agreement(np.array([True]),lead)
        value,who,bad = a.c.commit(old,extra,mix,lead,d)
        self.assertEqual(d[0],1)
        self.assertEqual(who[0],1)
        self.assertFalse(bad[0])
        self.assertAlmostEqual(value[0],(1-np.log2(1+2.**-8))/96)
        bill = a.c.cost('Adaptive',np.array([2]),d)
        self.assertEqual(bill['cached'],32*3+96+1)
        self.assertEqual(bill['reread'],32*3+96+1+64)
        self.assertEqual(bill['uncached'],32*3+sum(range(33,129))+33)

    def test_bad_evidence_stops(self):
        with self.assertRaises(AssertionError):
            a.agreement(np.array([True]),np.full((1,96),np.nan))

    def test_timing_separate(self):
        def rows():
            return {k:dict(worst='H',groups={'H':dict(vs_adaptive=.01 if k!='Agree' else .005)},
                           mean=20,passed=True) for k in a.RULES}
        cases = {o:{arm:dict(sets={part:rows() for part in a.SETS})
                    for arm in ('Most','Least')} for o in ('SG','GS')}
        self.assertTrue(a.decision(cases)['primary'])
        self.assertTrue(a.decision(cases)['timing'])
        cases['GS']['Most']['sets']['early']['Agree']['passed']=False
        self.assertFalse(a.decision(cases)['primary'])
        self.assertTrue(a.decision(cases)['timing'])
        cases['SG']['Most']['sets']['new']['Hold']['mean']=23
        self.assertFalse(a.decision(cases)['timing'])


class Incremental(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.model = live.te.Model(200,0,2701).double().eval().requires_grad_(False)
        cls.row = np.random.default_rng(33).integers(97,123,129,dtype=np.uint8)

    @torch.inference_mode()
    def test_cache_matches_full_attention(self):
        x = torch.tensor(self.row,dtype=torch.long)
        expected = F.log_softmax(self.model(x[:-1][None])[0][0],-1)
        before = live.te.model_hash(self.model)
        state = live.Cache(self.model)
        pieces = [state.predict(x[:32])]
        for i in range(32,128):
            pieces.append(state.predict(x[i:i+1]))
        torch.testing.assert_close(torch.cat(pieces),expected,rtol=0.,atol=1.e-10)
        self.assertEqual(live.te.model_hash(self.model),before)

    def test_stream_ties_keep_both(self):
        table = np.zeros((27,27,2)),np.zeros((27,27,27,2))
        nets = {i:self.model for i in (0,1,2,3,8)}
        x,choice = live.stream(nets,table,0,self.row,True)
        y,_ = live.stream(nets,table,0,self.row,False)
        np.testing.assert_array_equal(x,y)
        np.testing.assert_array_equal(choice,[0,0,96,2,4])

    def test_stream_release_drops_work(self):
        table = np.zeros((27,27,2)),np.zeros((27,27,27,2))
        other = live.te.Model(200,0,2711).double().eval().requires_grad_(False)
        other.embed.weight.zero_()
        other.embed.weight[0].fill_(1000)
        other.embed.weight[0,0]=1.e5
        nets = {i:(other if i==8 else self.model) for i in (0,1,2,3,8)}
        x,choice = live.stream(nets,table,0,self.row,True)
        y,_ = live.stream(nets,table,0,self.row,False)
        self.assertEqual(choice[1],0)
        self.assertLess(choice[2],96)
        self.assertEqual(choice[3],0)
        np.testing.assert_array_equal(x[:choice[2]],y[:choice[2]])

    def test_duration_measurement(self):
        times = np.ones((4,2,80),np.int64)*1000000
        times[:,1] //= 2
        meta = live.describe(times)
        self.assertEqual(meta['saving'],.5)
        self.assertTrue(meta['pass_time'])
        self.assertEqual(meta['groups']['S']['agree_ms'],.5)

    def test_timing_audit_checks_each_record(self):
        from verify_agreement import check_timings
        times = np.random.default_rng(9).integers(1000,3000,(4,2,80),dtype=np.int64)
        meta = live.describe(times)
        check_timings(meta,times)
        meta['rounds'][1]['saving'] += .001
        with self.assertRaises(AssertionError):
            check_timings(meta,times)
