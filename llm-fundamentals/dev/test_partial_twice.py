"""F134. Check causal activation, guard against stale writes and test each veto."""
from copy import deepcopy
import unittest

import numpy as np

import partial_twice as runner
import partial_score as score
import verify_partial_twice as check


class PartialTwice(unittest.TestCase):
    def test_wait_for_evidence(self):
        raw = np.zeros((600,128,1), np.float32)
        raw[[256,384]] = 1
        raw[410,:32] = 1
        raw[423,32:] = 1
        raw[512] = 1
        raw[513] = 1
        detector = runner.Twice()
        t = next(n for n,row in enumerate(raw,1) if runner.observe(detector,row))
        self.assertEqual(t,514)
        self.assertEqual(t,check.twice.crossing(raw[:,:,0]))
        self.assertEqual(detector.checks,t-256)

    def test_select_after_observing_both(self):
        t = 390
        raw = np.ones((check.N,128,2),np.float32)
        raw[:t,:,1] = -1
        raw[[274,t-1],:,0] = 8.
        raw[t,:32,1] = .5
        raw[t+1,:32,1] = .5
        raw[t+1,32:,1] = 2.
        writes = np.zeros(check.N,np.uint8)
        writes[t] = 1
        reference = raw.copy()
        check.unroll(raw,writes,reference,t)
        for i in (t-1,t,t+1,t+2):
            bad = writes.copy()
            bad[i] ^= 1
            with self.assertRaises(AssertionError):
                check.unroll(raw,bad,reference,t)
        raw[t-1,:,1] = 0.
        with self.assertRaises(AssertionError):
            check.unroll(raw,writes,reference,t)

    def setUp(self):
        ref = dict(trigger=4100,cost=dict(targets=99,weights=100,workspace_bytes=100,served_bytes=100),
                   probes={str(n):{k:dict(pair=1.) for k in ('story','play')} for n in check.TIMES},
                   online={k:dict(pair=1.) for k in score.LIVE})
        ref['probes']['4068']['play']['pair'] = 1.12
        self.arms = {k:deepcopy(ref) for k in ('Single','Permanent','Rolling','Twice')}
        self.arms['Rolling']['trigger'] = None
        self.arms['Single']['probes']['16384']['play']['pair'] = 1.1
        self.arms['Permanent']['cost']['targets'] = 100
        self.test = deepcopy(ref)
        self.test['cost'].update(weights=85,workspace_bytes=85,served_bytes=85)

    def outcome(self, quiet=None):
        x = np.array([0,1,0])
        y = np.array([0,0,1])
        v = score.compare(self.test,self.arms,x,y,4090,quiet,None)
        case = dict(arms=self.arms,first=4090,control=quiet,comparison=False)
        self.assertEqual(v,check.decide(case,self.test,x,y))
        self.assertEqual(v['changed'],2)
        return v['tests']

    def test_all_eight_margins(self):
        for group in [self.test['online'][k] for k in score.LIVE]+[
                self.test['probes'][n][k] for n in ('12260','16384') for k in ('story','play')]:
            group['pair'] = 1.03
            self.assertTrue(self.outcome()['passed'])
            group['pair'] = np.nextafter(1.03,2.).item()
            self.assertFalse(self.outcome()['twice'])
            group['pair'] = 1.

    def test_equal_budget_and_storage(self):
        self.assertTrue(self.outcome()['passed'])
        for k in score.COSTS:
            self.test['cost'][k] = 86
            self.assertFalse(self.outcome()['storage'])
            self.test['cost'][k] = 85
        self.test['cost']['targets'] = 98
        self.assertFalse(self.outcome()['targets'])

    def test_alarm_and_old_criteria(self):
        self.assertFalse(self.outcome(1900)['timely'])
        self.test['trigger'] = 4101
        self.assertFalse(self.outcome()['same_alarm'])
        self.test['trigger'] = 4100
        self.arms['Single']['probes']['16384']['play']['pair'] = 1.01
        self.assertFalse(self.outcome()['single'])


if __name__ == '__main__':
    unittest.main()
