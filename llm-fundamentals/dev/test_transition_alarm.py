import unittest

import numpy as np
import transition_alarm as m
from check_transition_alarm import independent


class TestTransitions(unittest.TestCase):
    def test_counts(self):
        row=np.frombuffer(b' '+b'ab'*64,dtype=np.uint8)
        events=m.pairs(row)
        self.assertEqual(tuple(events[[0,1,2],[1,2,1]]),(1,64,63))
        self.assertEqual(events.sum(),128)

    def test_causality(self):
        detector=m.Alarm()
        a=np.full(129,97)
        b=np.r_[np.tile([97,98],64),97]
        for _ in range(128):
            self.assertEqual(detector.observe(a)[1:],(0.,)*4)
        old=detector.counts.copy()
        cost=detector.observe(b)
        self.assertAlmostEqual(cost[0],64*(np.log2(27)+np.log2(32768+27)))
        self.assertAlmostEqual(cost[1],0.)
        self.assertEqual(detector.counts.sum(),old.sum()+128)
        self.assertGreater(detector.observe(b)[1],0.)
        self.assertEqual(detector.first,130)

    def test_stagger(self):
        rng=np.random.default_rng(75)
        rows=rng.integers(97,123,(204,129))
        metrics,trace=m.detect(rows,172)
        np.testing.assert_allclose(trace[128::16,3],0,atol=1e-9)
        np.testing.assert_allclose(trace[136::16,4],0,atol=1e-9)
        self.assertLess(independent(rows,trace,metrics),1e-7)
        rows[195:]=97
        np.testing.assert_array_equal(m.detect(rows,172)[1][:195],trace[:195])

    def test_recount(self):
        rows=np.full((256,129),97)
        rows[176:,1::2]=98
        result,trace=m.detect(rows,176)
        self.assertTrue(result['passed'])
        self.assertLess(independent(rows,trace,result),1e-7)
        self.assertFalse(m.decision(176,176)['passed'])
        self.assertTrue(m.decision(176,208)['passed'])
        self.assertFalse(m.decision(176,None)['passed'])
