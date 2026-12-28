"""F141. Boundary, calibration, cache billing and agreement checks."""
import unittest

import numpy as np

import reopen_score as r


class Replay(unittest.TestCase):
    def test_hidden_outcome_visible_entropy(self):
        x = np.zeros((1,128,2))
        x[:,32] = 16
        loss, h = r.signals(x,x)
        self.assertEqual(loss[0,0,0],0.)
        self.assertEqual(loss[0,1,0],.5)
        self.assertEqual(h[0,0,0],1.)
        self.assertEqual(h[0,15,0],1.)
        self.assertEqual(h[0,16,0],0.)

    def test_strict_guard_billing_reentry(self):
        raw = np.ones((1,128,2))
        raw[:,:,1] += 10.
        eligible = np.ones((1,96,2),bool)
        route, flags = r.continuous(raw,1,eligible,eligible)
        self.assertEqual(route[0,0],2)
        self.assertTrue((route[0,1:17]==0).all())
        self.assertEqual(route[0,17],2)
        np.testing.assert_array_equal(np.flatnonzero(flags),np.arange(0,96,17))
        self.assertEqual(r.charges(route)[0],128+33+85)
        self.assertEqual(r.charges(np.zeros_like(route))[0],128)

    def test_prefix_must_agree(self):
        raw = np.ones((1,128,2))
        raw[:,32:,0] += 10.  # Prefix tie favors zero. Only reader one leads.
        high = np.ones((1,96,2),bool)
        route, flags = r.continuous(raw,1,high,high)
        self.assertTrue((route==2).all())
        self.assertEqual(flags.sum(),1)

    def test_restart_equal_shares(self):
        raw = np.ones((1,128,2))
        raw[:,32:,1] = 40.
        route = np.zeros((1,4,96),np.int8)
        route[:,:,[0,1,18]] = 2
        cost = r.emitted(raw,route)[0,0] * r.LOG
        np.testing.assert_allclose(cost[[0,1,2,18]],[1+r.LOG,1,1,1+r.LOG],atol=1e-10)

    def test_only_opening_calibrates(self):
        rng = np.random.default_rng(141)
        raw, entropy = rng.random((2,73,128,2),dtype=np.float32)*4
        a = r.replay(raw,entropy,0,2.,2.)
        raw[65:] *= 3
        entropy[65:] *= 2
        b = r.replay(raw,entropy,0,2.,2.)
        for x,y in zip(a,b):
            np.testing.assert_array_equal(x[0],y[0])


    def test_only_active_reader_can_call(self):
        raw = np.ones((1,128,2))
        eligible = np.zeros((1,96,2),bool)
        eligible[:,:,1] = True
        routes, flags = r.continuous(raw,0,eligible,eligible)
        self.assertFalse(np.any(routes))
        self.assertFalse(np.any(flags))

    def test_calls_distinct_from_switches(self):
        routes = np.full((1,4,96),2,np.int8)
        # One stays busy, one toggles twice, one alert never resolves.
        routes[:,1,:] = 0
        routes[:,2,1:18] = 1
        routes[:,2,19:] = 0
        flags = np.zeros((1,96),bool)
        flags[0,0] = True
        stats = r.activity(routes,np.array([0]),flags)
        self.assertEqual(stats['calls'],[1,0,2,1])
        self.assertEqual(stats['reentries'],[0,0,1,0])
        self.assertEqual(stats['switches'],[0,0,2,0])
        self.assertEqual(stats['entropy_first'],1)

    def test_recovery_failures_count(self):
        routes = np.full((1,4,96),2,np.int8)
        routes[:,1,:] = 0
        routes[:,2,:33] = 0
        routes[:,2,34:] = 1
        routes[:,3,32:] = 1
        flags = np.zeros((1,96),bool)
        loss = np.zeros((1,6,96))
        loss[:,4] = 3.
        result = r.recovery(loss,routes,np.array([0]),flags,True)
        self.assertEqual(result['wins'],1)
        self.assertEqual(result['active']['wait'],[0.,64.,1.,0.])
        self.assertEqual(result['solo']['wait'],[64.,64.,2.,0.])
        self.assertEqual(result['first_calls'],[0,0,1,0])
        self.assertEqual(result['incoming_switches'],[0,0,1,1])

    def test_rare_failure_or_extra_work_blocks_preference(self):
        group = {k:[2.,2.01,2.009,2.008,3.,1.9] for k in (*r.PARTS,'Mixed')}
        group['saved'] = {k:[0,.4,.4,.39] for k in r.STREAMS}
        timing = {k:dict(saved=[0,.3,.3,.3]) for k in r.STREAMS}
        groups = {k:group for k in ('all',*r.SEEDS)}
        self.assertTrue(r.judge(groups,timing)[1]['entropy'])
        group['saved']['Sparse'][3] = .37
        checks,prefer = r.judge(groups,timing)
        self.assertTrue(checks['Confidence']['pass'])
        self.assertFalse(prefer['entropy'])
        group['First'][2] = 2.04
        self.assertFalse(r.judge(groups,timing)[0]['Error']['pass'])


if __name__=='__main__':
    unittest.main()
