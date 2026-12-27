"""Synthetic checks for F00075 comparisons."""
from copy import deepcopy
import unittest

import numpy as np

import transfer_alarm as exp


class TestTransfer(unittest.TestCase):
    def test_swap_both_edges(self):
        phrase = b'a beach e'
        row = np.frombuffer(phrase, np.uint8)[None]
        self.assertEqual(exp.swap(row).tobytes(), b'e baech a')
        np.testing.assert_array_equal(exp.swap(exp.swap(row)), row)

    def test_causal_fork(self):
        first = np.array([np.frombuffer(b'ab'*64+b'a', np.uint8)]*1024)
        a = exp.pc.Alarm()
        exp.trace(a, first)
        b = deepcopy(a)
        c = deepcopy(a)
        exp.trace(b, first[:40])
        exp.trace(c, exp.swap(first[:40]))
        self.assertIsNone(b.first)
        # Only a and b occur in the original. Force an overlapping predecessor
        # on the swapped stream via b, whose next symbol changes to e.
        self.assertEqual(c.first, 1056)
        self.assertEqual(a.t, 1024)
        self.assertIsNone(a.first)
        self.assertFalse(np.array_equal(b.base.window, c.base.window))

    def test_exact_clock(self):
        for t,r in [(None,'missed'), (6144,'premature'), (6145,'mixed'),
                    (6175,'mixed'), (6176,'detected'), (6272,'detected'),(6273,'late')]:
            self.assertEqual(exp.decide(True,t),r)
        self.assertEqual(exp.decide(False,None),'quiet')
        self.assertEqual(exp.decide(False,6144),'premature')
        self.assertEqual(exp.decide(False,6145),'unwanted')
        self.assertEqual(exp.decide(False,12288),'unwanted')

    def test_suffixes(self):
        names = ['H','G','laterH','laterG','driftH','driftG']
        streams = {k: np.frombuffer(bytes([97+i])*129, np.uint8)[None] for i,k in enumerate(names)}
        for a,b in [('GH','GX'),('HH','HX')]:
            np.testing.assert_array_equal(exp.swap(exp.suffix(streams,b)),exp.suffix(streams,a))
        for a,b in [('GH','H'),('HG','G'),('GG','laterG'),('HH','laterH'),
                    ('GG-drift','driftG'),('HH-drift','driftH')]:
            self.assertIs(exp.suffix(streams,a),streams[b])


if __name__ == '__main__':
    unittest.main()
