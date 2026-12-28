"""C52 controls for independent streams and pair-level inference."""
from unittest import TestCase

from fresh_pairs import decision, describe, resamples, streams


class FreshPairs(TestCase):
    def test_disjoint_streams(self):
        self.assertEqual([s for p in range(32) for s in streams(p)], list(range(52000, 52064)))
        with self.assertRaises(ValueError):
            streams(32)

    def test_bootstrap_samples_within_pools(self):
        samples = resamples()
        self.assertEqual(len(samples), 20000)
        for sample in samples:
            self.assertEqual(len(sample), 32)
            self.assertTrue(0 <= min(sample[:16]) <= max(sample[:16]) < 16)
            self.assertTrue(16 <= min(sample[16:]) <= max(sample[16:]) < 32)

    def test_individual_reversal_and_tied_pair(self):
        def point(a, b):
            def score(x):
                return dict(own=.25, borrowed=.25+x)
            return dict(comparisons=dict(A=score(a), B=score(b), Both=score((a+b)/2)),
                        overlap=.5)

        rows = [point(.125, -.125)]*16 + [point(.125, 0)]*16
        s = describe(rows, resamples())
        self.assertEqual(s['individuals'], [32, 16, 16])
        self.assertEqual(s['pairs'], [16, 16, 0])
        self.assertEqual(s['split'], 16)
        self.assertEqual(s['gain'], .03125)
        self.assertEqual(s['pools'], [0, .0625])
        self.assertEqual(s['interval'], [.03125, .03125])

    def test_later_checkpoints_must_agree(self):
        own = dict(pools=[.01, .02], interval=[.005, .025])
        other = dict(pools=[-.01, -.02], interval=[-.025, -.005])
        self.assertEqual(decision({'32': own, '64': own}), 'Own')
        self.assertEqual(decision({'32': other, '64': other}), 'Borrowed')
        for bad in [other, dict(own, pools=[-.01, .02]), dict(own, interval=[0, .02])]:
            self.assertEqual(decision({'32': own, '64': bad}), 'Inconclusive')
