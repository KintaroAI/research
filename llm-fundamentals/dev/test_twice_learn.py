"""F131. A running count, strict thresholds, a late event and independent reconstructions."""
import unittest
import numpy as np
from twice_learn import Twice,TRIALS
from verify_twice import crossing,TRIALS as EXPECTED
from rare_passages import flag,losses


class TwiceTests(unittest.TestCase):
    def replay(self,raw):
        values=losses(raw)
        mask=flag(values)['Twice']
        alarm=next((i+1 for i,v in enumerate(mask) if v),None)
        detector=Twice()
        live=next((i+1 for i,v in enumerate(values) if detector.observe(v)),None)
        self.assertEqual(live,alarm)
        self.assertEqual(live,crossing(raw))
        self.assertEqual(detector.checks,len(raw if live is None else raw[:live])-256)
        return live

    def test_boundary(self):
        for gap in (1,127,128):
            a=np.zeros((500,128),np.float32)
            a[[256,256+gap]]=1.
            self.assertEqual(self.replay(a),257+gap if gap<=127 else None)

    def test_only_suffix(self):
        a=np.zeros((600,128),np.float32)
        a[400:450,32:]=2.
        self.assertIsNone(self.replay(a))

    def test_rolling(self):
        a=np.random.default_rng(124).random((900,128)).astype(np.float32)
        a[[645,736]]+=10
        self.assertEqual(self.replay(a),737)

    def test_trials(self):
        self.assertEqual(list(TRIALS),EXPECTED)
