import unittest

import torch

from copy_window import recent


class Window(unittest.TestCase):
    def test_different_from_last_and_all(self):
        rows=[torch.tensor([cost]*128,dtype=torch.float32)
              for cost in [[9,1],[1,3],[1,3],[1,3],[3,1]]]
        self.assertEqual(recent(rows),0)
        self.assertEqual(recent([r.flip(1) for r in rows]),1)

    def test_counts_each_character(self):
        rows=[torch.ones((128,2)) for _ in range(4)]
        rows[0][:,0]=0.
        for row in rows[1:]:
            row[:,1]=.875
        self.assertEqual(recent(rows),0)

    def test_tie_and_missing_history(self):
        rows=[torch.ones((128,2)) for _ in range(4)]
        self.assertEqual(recent(rows),0)
        with self.assertRaises(ValueError):
            recent(rows[:3])
