import unittest
import numpy as np

import byte_selector as b


class TestSelector(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(55)
        self.counts = rng.integers(low=0, high=100, size=(256, 256, 2))

    def test_shuffled_blocks(self):
        blocks = np.array([[10, 65, 97], [116, 10, 65]], dtype='u1')
        raw = b.raw_counts(blocks)
        self.assertEqual(raw.sum(), 4)
        self.assertEqual(raw[10, 65], 2)
        self.assertEqual(raw[97, 116], 0)
        letters = b.collapse(raw, 'letters')
        self.assertEqual(letters.sum(), 1)
        self.assertEqual(letters[0, 0], 1)
        layout = b.collapse(raw, 'layout')
        self.assertEqual(layout.shape, (206, 206))
        self.assertEqual(layout.sum(), 4)

    def test_smoothing(self):
        counts = np.zeros((2, 2, 2), dtype=np.int64)
        counts[1, 1, 1] = 3
        np.testing.assert_allclose(b.likelihoods(counts)[1, 1], [.5, .8])

    def test_causality_and_exact_updates(self):
        raw = b'AB.abc abc?! aBCb' * 20
        for rule in b.RULES:
            table = np.stack([b.collapse(t, rule) for t in self.counts.transpose(2, 0, 1)], axis=2)
            prob = b.likelihoods(table)
            prior, _ = b.choose(raw, rule, prob)
            b.verify_online(raw, rule, table, prior)
            self.assertEqual(prior[0], .5)
            for pos in [0, 1, 16, 127, 128, len(raw)-1]:
                changed = raw[:pos] + b'Z'*(len(raw)-pos)
                check, _ = b.choose(changed, rule, prob)
                np.testing.assert_array_equal(check[:pos+1], prior[:pos+1])

    def test_controls(self):
        for key, other in [('letters', b'fO!oBA!'), ('layout', b'Gx.TeR?')]:
            n = b.classes(key)[1]
            probs = b.likelihoods(self.counts[:n, :n])
            first, evidence = b.choose(b'Fo.ObA?', key, probs)
            second, _ = b.choose(other, key, probs)
            np.testing.assert_array_equal(first, second)
            if key == 'letters':
                self.assertEqual(evidence, 3)
                self.assertEqual(first[1], .5)
                self.assertAlmostEqual(first[3], (254*first[2]+1)/256)

    def test_switch_cost_and_uninterrupted_age(self):
        route = np.array([0, 1, 1, 0, 1, 1, 0, 0])
        self.assertEqual(b.work(route, 4), dict(requested=1, extra=6, positions_per_byte=1.75))
        report = b.traffic(route, np.zeros(8))
        self.assertEqual(report['changes'], 4)
        self.assertEqual(report['within'], 4)
        self.assertTrue(all(x['n'] == 0 and x['correct'] is None for x in report['by_age']))

    def test_repeat_audit(self):
        # An unaligned match whose first 128 targets are one sampled block.
        snippet = bytes(range(138))
        raw = b'x'*13 + snippet + b'yy'
        probe = b'z'*74 + snippet + b'zz'
        texts = (probe, b'y'*448)
        m = b.repeat_spans(raw, np.array([12]), texts, 'B')
        self.assertEqual(m, [dict(train='B', train_span=[13, 151], probe='A',
                                  fresh_span=[74, 212], sampled_target_starts=[13])])
        intervals = b.merged_ranges(m + [dict(probe='A', fresh_span=[120, 215])])
        self.assertEqual(intervals, {'A': [[74, 215]], 'B': []})
        labels = np.tile([1, 0], 230)
        keep = b.keep_targets(labels, intervals)
        self.assertTrue(keep[::2].all())
        np.testing.assert_array_equal(np.flatnonzero(~keep[1::2]), np.arange(74, 215))
        self.assertEqual(b.repeat_spans(raw[:13+127], np.array([]), texts, 'A'), [])

    def test_repeat_exclusion_does_not_reset_choices(self):
        cost = np.array([[1., 10.], [10., 1.], [2., 3.], [1., 2.]])
        exact = b.paths.filter_prior(cost) > .5
        labels = np.array([0, 1, 0, 0])
        keep = np.array([False, True, False, True])
        s = b.sensitivity(cost, labels, {}, exact, keep)['scores']
        self.assertEqual(s['hard']['B'], 10.)
        self.assertEqual(s['source']['B'], 1.)

    def test_gates_require_both_domains_and_orders(self):
        def row():
            return dict(scores=dict(full=dict(all=2., A=2., B=2.), half=dict(all=2.1),
                                    hard=dict(all=2.), source=dict(A=2., B=2.)))
        rows = {'512-A': row(), '512-B': row()}
        self.assertEqual(b.gates(rows, 'full'), dict(quality=True, close_to_hard=True))
        rows['512-B']['scores']['source']['A'] = 1.84
        self.assertFalse(b.gates(rows, 'full')['quality'])
        rows['512-A']['scores']['hard']['all'] = 1.96
        self.assertFalse(b.gates(rows, 'full')['close_to_hard'])


if __name__ == '__main__':
    unittest.main()
