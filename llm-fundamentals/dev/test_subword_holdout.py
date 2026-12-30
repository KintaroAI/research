"""F268. Synthetic controls with no trained weights."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from subword_holdout import safe,context,repeats,select,training_hits,BANK


class FilterTests(unittest.TestCase):
    def test_negative(self):
        a = dict(text=' one day the cat walked down the road',marker='cat',pos=3)
        b = dict(text=' one day the dog walked down the road',marker='dog',pos=3)
        self.assertTrue(safe(a) and safe(b))
        self.assertEqual(repeats(a),repeats(b))
        self.assertFalse(safe(dict(a,pos=6)))
        self.assertFalse(safe(dict(a,text=' one day the cat played with the rabbit')))
        self.assertFalse(safe(dict(a,text=' one day the cat looked at the picture')))
        self.assertIn('walk',context(a))

    def test_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            a = np.arange(64,dtype='<u2')
            a.tofile(p/'train.bin')
            keys = {a[i:i+8].tobytes() for i in range(56)}
            actual = training_hits(p,{17,44},keys)
            self.assertEqual(actual,{a[i:i+8].tobytes() for i in (14,11,41,38)})

    def test_too_few(self):
        found,support = select([])
        self.assertFalse(found)
        self.assertEqual(len(support),2*len(BANK))


if __name__=='__main__':
    unittest.main()
