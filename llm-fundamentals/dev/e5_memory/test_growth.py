import tempfile
import unittest
from pathlib import Path

import numpy as np

from .growth import ARMS, Forest, D, exact, work
from .growth_gate import ragged, damage, coverage, real


class Growth(unittest.TestCase):
    def test_ties(self):
        for arm in ARMS:
            ragged(arm)
            damage(arm)

    def test_boundary(self):
        rng = np.random.default_rng(624)
        x = rng.normal(size=(1024,D)).astype(np.float32)
        x /= np.linalg.norm(x,axis=1,keepdims=True)
        for arm in ARMS:
            self.assertEqual(real(arm,x,x[500:]),4)
            tree = Forest(arm)
            joins = reads = 0
            for v in x:
                i,c = tree.insert(v)
                joins += i
                reads += c
            bill = work(len(x),arm=="Near")
            self.assertEqual(bill["merges"],joins)
            self.assertEqual(bill["comparisons"],reads)
            self.assertEqual(tree.query(x[17])["reads"],352)
            coverage(tree)
            with tempfile.TemporaryDirectory() as d:
                tree.export(d)
                np.testing.assert_array_equal(np.load(Path(d)/arm/"vec_0.npy"),x)

    def test_nearest(self):
        x = np.eye(32,D,dtype=np.float32)
        x[2] = x[0]
        x[3] = x[0]
        for arm in ARMS:
            tree = Forest(arm)
            for v in x:
                tree.insert(v)
            self.assertEqual(tree.levels[1].meta[0][0].tolist(),[0,1 if arm=="Time" else 2,0,32])
            self.assertEqual(exact(x,x[0])["ranking"],[0,2,3,1])
