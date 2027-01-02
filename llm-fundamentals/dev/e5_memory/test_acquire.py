"""F646 synthetic decisions, eligibility and checkpoint integrity."""
import unittest

import numpy as np
import torch

from .acquire import compare_state, eligible, fixtures, group


class Acquisition(unittest.TestCase):
    def test_axes(self):
        self.assertEqual(fixtures(),4)
        self.assertEqual(sorted(np.concatenate([group(i) for i in range(8)])),list(range(256)))
        self.assertEqual(group(0)[:8].tolist(),[0,2,1,3,32,34,33,35])

    def test_gate(self):
        s = dict(matches=48,cells=[[14,9],[13,12]],panels=1)
        self.assertTrue(eligible(s,2.,3.))
        for part in (dict(matches=47),dict(cells=[[15,8],[13,12]]),dict(panels=0)):
            self.assertFalse(eligible(dict(s,**part),2.,3.))
        self.assertFalse(eligible(s,3.,3.))

    def test_checkpoint(self):
        def state(t):
            return dict(state={2:dict(step=torch.tensor(t),moment=torch.ones(4))},params=[dict(lr=.03)])
        self.assertEqual(compare_state(state(128),state(128)),2)
        with self.assertRaises(ValueError):
            compare_state(state(128),state(129))


if __name__=="__main__":
    unittest.main()
