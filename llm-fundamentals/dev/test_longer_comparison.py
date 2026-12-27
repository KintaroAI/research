import unittest
from copy import deepcopy
import numpy as np
import longer_comparison as run
from check_longer_comparison import recount


class Check(unittest.TestCase):
    def test_data(self):
        rows=np.random.default_rng(8).integers(97,123,(251,129),dtype=np.uint8)
        d=run.Alarm()
        trace=run.track(d,rows)
        np.testing.assert_allclose(trace,recount(rows),rtol=0,atol=1e-7)
        np.testing.assert_allclose(trace[196:],recount(rows,196),rtol=0,atol=1e-7)
        prior=run.short.rows_seen(run.short.Alarm(),rows)
        run.match(trace,prior)
        self.assertEqual(d.t,251)

    def test_cut(self):
        rows=np.full((300,129),97,dtype=np.uint8)
        d=run.Alarm()
        prefix=run.track(d,rows[:200])
        alternate=deepcopy(d)
        rows[200:,1::2]=98
        new=run.track(alternate,rows[200:])
        full=run.track(run.Alarm(),rows)
        np.testing.assert_array_equal(full,np.vstack((prefix,new)))
        self.assertEqual(alternate.first,202)
        self.assertIsNone(d.first)
        self.assertGreater(full[201,1],64)
        self.assertLess(abs(full[201,0]),1e-8)

    def test_stage(self):
        self.assertEqual(run.schedule('trial2811')[0],2811)
        self.assertEqual(run.schedule('shifted'),run.short.schedule('shifted'))
        fake=np.zeros((222,32))
        fake[198,20]=65
        scores=run.compare(fake,190,199)
        self.assertEqual(scores['current']['age'],21)
        self.assertEqual(scores['current']['delay'],9)
        self.assertFalse(scores['short']['passed'])
