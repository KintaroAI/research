"""Synthetic routing, ties, and attribution checks for F657."""
import unittest

import numpy as np

from .stage_articles import PATHS, fixtures
from .stage_score import allocation, compare, sample


class Scoring(unittest.TestCase):
    def test_paths(self):
        fixtures()

    def test_constant_cut(self):
        # A single scoring stage decides every result.
        for j in range(3):
            state = sample(np.repeat(np.arange(4),[3,2,1,4]))
            flags = {a:np.full((10,4),a[j]=="J") for a in PATHS}
            totals = allocation(state,flags)
            self.assertEqual([round(float(v["net"])) for v in totals.values()],
                             [10*int(i==j) for i in range(3)])
            c = compare(state,flags,"SSS","JJJ")["stages"][-1]
            self.assertEqual((c["gained"],c["lost"],c["ci95_pp"]),(0,10,[-100.,-100.]))

    def test_interaction(self):
        # Two cuts must both change, each accounts for half the effect.
        s = sample(np.arange(6))
        flags = {a:np.full((6,4),a[0]==a[2]=="J") for a in PATHS}
        parts = allocation(s,flags)
        self.assertEqual([v["net"] for v in parts.values()],[3.,0.,3.])
