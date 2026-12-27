"""Specific F00046 safeguards. Existing suites also check the MLP, visits and filter."""
import unittest

import numpy as np
import torch

import endings_in_context as ec
import independent_mlp as mlp
import small_networks as sn


class TestEndings(unittest.TestCase):
    def test_conflict_labels(self):
        train = sn.samples(b'abcdefghz')
        examples = np.vstack([sn.samples(raw) for raw in
                              (b'abcdaaaab', b'abcdbbbby', b'zzzzefghz',
                               b'abcdefgha', b'abcdefghz')])
        table = np.arange(27**4)
        e = sn.suffix(examples[:, :8])
        table[e[1]] = table[e[2]]
        np.testing.assert_array_equal(ec.classify(examples, train, table), [1, 2, 3, 4, 5])

    def test_seam_is_strictly_after_first_input(self):
        seams = np.zeros(40, dtype=bool)
        seams[[0, 11, 20, 25]] = True
        correct = [not any(seams[t-7:t+1]) for t in range(8, 40)]
        np.testing.assert_array_equal(ec.intact_windows(seams), correct)

    def test_prior_excludes_current_loss(self):
        scores = dict(S4=np.ones(36), G4=np.full(36, 4.), Counts=np.zeros(36))
        a = ec.predictions(scores)
        scores['G4'][14:] = .1
        b = ec.predictions(scores)
        for arm in ('Hybrid', 'Pair'):
            p = arm + '_prior'
            np.testing.assert_array_equal(a[p][:15], b[p][:15])
            self.assertNotEqual(a[p][15], b[p][15])
            self.assertEqual(a[p][0], .5)
            np.testing.assert_array_equal(a[arm][:14], b[arm][:14])
        self.assertAlmostEqual(a['Pair'][0], -np.log2((.5 + .0625)/2))
        self.assertNotEqual(a['Hybrid_prior'][1], a['Pair_prior'][1])

    def test_output_matches_single_network(self):
        bank = mlp.Bank(1, device='cpu')
        rows = sn.samples(b'abcd efghijklmnop qrstuvwxyz')
        table = np.zeros(sn.NGRAM, dtype=np.int64)
        bits = ec.frozen(rows, table, {'S4': bank.weights}, sn.Counts())
        logits = bank.logits(torch.from_numpy(rows[:, :8]), torch.zeros(len(rows), dtype=torch.long))
        p = torch.softmax(logits.double(), 1)
        expected = -torch.log2(p[np.arange(len(rows)), rows[:, 8]])
        np.testing.assert_allclose(bits['S4'], expected.numpy(), atol=1e-6)
        np.testing.assert_allclose(bits['Counts'], np.log2(27))

    def test_cutoffs(self):
        ok = dict(damage=1., saved=.5, vs_hybrid=.02, vs_g4=.01)
        self.assertEqual(ec.decision([ok, ok]), dict(keep_snapshot=True, half_recovered=True,
                                                     stop_short=False))
        bad = dict(damage=0., saved=1., vs_hybrid=.019, vs_g4=0.)
        self.assertEqual(ec.decision([ok, bad]), dict(keep_snapshot=False, half_recovered=False,
                                                      stop_short=False))
        self.assertTrue(ec.decision([bad, bad])['stop_short'])

    def test_event_history(self):
        age = ec.since(np.array([False, False, True, False, False, True]))
        np.testing.assert_array_equal(age, [-1, -1, 0, 1, 2, 0])


if __name__ == '__main__':
    unittest.main()
