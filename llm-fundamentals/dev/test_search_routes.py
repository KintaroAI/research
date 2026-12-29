"""CPU fixtures for causal tree attention and the F174 controls."""
import unittest
import torch
from search_routes import known, cover, compare_scalar
from search_tree import build, descend, local_start, read


class TreeTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(174)
        self.q, self.k, self.v = torch.randn(3, 2, 3584, 64, dtype=torch.float64)

    def test_known(self):
        self.assertEqual(known('cpu'), (256, 128))

    def test_partitions(self):
        pos = torch.arange(0, 3584, 121)
        compare_scalar(self.q, self.k, self.v, pos)
        for n in (1, 3, 4, 8):
            cut = local_start(pos)
            plan = descend(self.q[:, pos], build(self.k, self.v), cut, beam=n)
            cover(plan, cut)
            self.assertLessEqual(int(plan.visits.max()), (2*n+1)*7)

    def test_exact_when_all_open_or_constant(self):
        pos = torch.arange(14, 3584, 79)
        q = self.q[:, pos]
        for k, n in ((self.k, 128), (self.k[:, :1].expand_as(self.k), 2)):
            tree = build(k, self.v)
            plan = descend(q, tree, local_start(pos), beam=n)
            out = read(q, k, self.v, pos, plan, summaries=True)
            expected = []
            for i, t in enumerate(pos):
                p = ((q[:, i:i+1] @ k[:, :t+1].transpose(1, 2))/8).softmax(-1)
                expected.append(p @ self.v[:, :t+1])
            torch.testing.assert_close(out, torch.cat(expected, 1), rtol=1e-13, atol=1e-13)

    def test_unseen_future(self):
        pos = torch.tensor([1120, 1537])
        def result(k, v):
            tree = build(k, v)
            plan = descend(self.q[:, pos], tree, local_start(pos))
            return read(self.q[:, pos], k, v, pos, plan, summaries=True)
        old = result(self.k, self.v)
        self.k[:, 1538:] = 1e8
        self.v[:, 1538:] = -1e8
        torch.testing.assert_close(result(self.k, self.v), old, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
