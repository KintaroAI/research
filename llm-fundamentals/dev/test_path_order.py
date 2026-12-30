import unittest

import numpy as np
import torch

import audit236
import audit250
import path_order as mod


class TestRounds(unittest.TestCase):
    def test_budget(self):
        for rounds in mod.ROUNDS.values():
            self.assertEqual(len(rounds), 8)
            self.assertEqual(sum(rounds), 128)

    def test_scores(self):
        torch.set_num_threads(1)
        z = torch.randn(1, 8192, 4, 3, 64, generator=torch.Generator().manual_seed(250))
        query = [4096, 5378, 7999]
        bank = mod.coarse.Bank(z, [0]*3, query)
        for f in mod.FACTORS:
            bank.start(f)
            saved = bank.l.clone()
            for a, widths in mod.ROUNDS.items():
                y, addresses, levels, roots = mod.rerank(bank, a)
                self.assertTrue((roots>=widths[0]).all())
                self.assertTrue(torch.equal(saved, bank.l))
                self.assertTrue(torch.equal((levels>=0).sum(1), (saved>=0).sum(1)+128))
                for i, q in enumerate(query):
                    sl = slice(4*i, 4*i+4)
                    ref = audit236.direct(z[0].numpy(), q, addresses[sl].numpy(), levels[sl].numpy())
                    np.testing.assert_allclose(y[i].numpy(), ref, atol=2e-6)

    def test_strict(self):
        scores = np.array([[[1, 0], [0, 1]], [[1, 1], [0, 1]], [[0, 1], [1, 0]]])
        self.assertEqual(audit250.wins(scores).tolist(), [True, False, False])


if __name__=='__main__':
    unittest.main()
