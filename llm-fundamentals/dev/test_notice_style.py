"""F123. Small exact checks of access, timing and forecast accounting."""
import unittest

import numpy as np
import torch

import notice_style as job
from notice_score import serve, intervals, decide, LIVE


class Logic(unittest.TestCase):
    def test_schedule(self):
        original = np.arange(20)
        other = np.array([-4,-3,-2,-1])
        np.testing.assert_array_equal(job.insert(original,other,2), np.r_[-4,-3,0:20,-2,-1])
        self.assertEqual(job.schedule('Early'), (0,4052,4308,6100,12244,16384))
        self.assertEqual(job.schedule('Late'), (0,4084,4340,6132,12276,16384))

    def test_variance(self):
        b = np.r_[np.ones(32)*99, np.tile([1.,3.],128), np.ones(32)*2.9]
        self.assertFalse(job.alert(b, None, 'Loss'))
        b[-32:] += .06
        self.assertTrue(job.alert(b, None, 'Loss'))
        self.assertFalse(job.alert(b[64:], None, 'Loss'))

    def test_progress(self):
        moving = np.r_[np.ones(32)*5, np.ones(32)]
        self.assertTrue(job.alert(moving, np.full(32,1.04), 'Progress'))
        self.assertFalse(job.alert(moving, np.full(32,1.0299), 'Progress'))

    def test_only_suffix(self):
        costs = np.zeros((3,128,2))
        costs[:, :32] = 100
        costs[0,:,1] = -1
        costs[1,32:,1] = 99
        costs[2,32:] = np.log(2.)
        vals = serve(costs, {'one':slice(None)}, np.array([0,0,1]))['one']
        self.assertEqual(vals['available'], 2)
        self.assertEqual(vals['writes'], 1)
        self.assertAlmostEqual(vals['pair'], (1/96+1)/3)
        self.assertAlmostEqual(vals["first"], 1/3)
        self.assertAlmostEqual(vals['second'], (99/np.log(2.)+1)/2)

    def test_separate_held(self):
        v = serve(np.ones((2,128,1)), {'k':slice(None)})['k']
        self.assertIsNone(v['second'])
        self.assertIsNone(v['writes'])
        self.assertAlmostEqual(v['pair'], 1/np.log(2.))

    def test_regions(self):
        r = intervals(4052, job.job.mask())
        raw = set(range(4052,4052+8192))
        self.assertEqual(set(r['story']) | set(r['play']), raw)
        self.assertEqual(len(r['story']),6144)
        self.assertTrue(set(r['story']).isdisjoint(r['play']))
        self.assertEqual(r['return'].start,4052+8192)

    def test_gates(self):
        from copy import deepcopy
        d = {k:dict(pair=1.) for k in LIVE}
        a = {r:dict(online=deepcopy(d), probes={str(t):deepcopy(d) for t in job.schedule('Late')},
                    trigger=4096, cost={'targets':100}) for r in job.ARMS}
        a['Permanent']['cost']['targets'] += 1
        a['Single']['probes']['16384']['play']['pair'] += .04
        for key in ('Progress','Loss'):
            a[key]['probes']['4084']['play']['pair'] += .04
        self.assertTrue(decide(a,{},4084)['Loss']['saved'])
        self.assertFalse(decide(a,{'Loss':2048},4084)['Loss']['passed'])
        a['Progress']['trigger'] = 4032
        self.assertFalse(decide(a,{},4084)['Progress']['timely'])
        a['Progress']['trigger'] = 4288
        self.assertFalse(decide(a,{},4084)['Progress']['timely'])
        a['Loss']['online']['return']['pair'] += .04
        self.assertFalse(decide(a,{},4084)['Loss']['passed'])

    def test_independent_promoted(self):
        from copy import deepcopy
        torch.set_num_threads(1)
        model = job.job.te.Model(200,0,2701)
        opt = job.job.slow_optimizer(model)
        learner = ([model], [opt], [0])
        row = torch.arange(129)
        job.job.step(learner, row, 'Single', None, None)
        snapshot = deepcopy(job.job.model_state(*learner))
        job.job.step(learner, row, 'Single', None, None)
        job.promote(learner,snapshot)
        start = job.fingerprint(job.job.model_state(*learner))
        self.assertEqual(start['steps'],[2,1])
        _, k = job.job.step(learner, row,'Winner',None,None)
        end = job.fingerprint(job.job.model_state(*learner))
        for key in ('steps','models','optimizers'):
            self.assertNotEqual(start[key][k],end[key][k])
            self.assertEqual(start[key][1-k],end[key][1-k])
