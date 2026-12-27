"""Checks for the single count-to-presence intervention."""

from collections import Counter
import unittest

import order_branches as old
import trace_saturation as ts


class TraceTests(unittest.TestCase):
    def test_old_features_and_geometry(self):
        self.assertEqual(ts.CASES[:len(old.CASES)], old.CASES)
        self.assertEqual(len(ts.CASES), 541)
        for case in ts.CASES:
            n, i, j = case
            for rule in ts.RULES:
                self.assertEqual(ts.stream(case, rule, False), old.cues(case, rule))
            x, y = (ts.stream(case, r, True) for r in ts.RULES)
            self.assertEqual(Counter(x), Counter(y))
            self.assertEqual(len(x), n+4)
            self.assertEqual(x[:i], (ts.NEUTRAL,) * i)
            self.assertEqual(x[j+4+1:], (ts.NEUTRAL,) * (n-1-j))
            for opening in (x, y):
                first, last = [k for k, tile in enumerate(opening) if tile == ts.TILES[1]]
                self.assertEqual(last-first, j-i)
                self.assertEqual(opening[first+1:last], (ts.NEUTRAL,) * (j-i-1))

    def test_change_only_the_feature_multiplicity(self):
        signals = [ts.stream((8, 1, 2), r, True) for r in ts.RULES]
        raw, clipped = ts.Selector(False), ts.Selector(True)
        for signal in signals:
            self.assertEqual(clipped.features(signal), {k: 1 for k in raw.features(signal)})
        self.assertEqual(clipped.features(signals[0]), clipped.features(signals[1]))
        self.assertEqual([raw.features(s)[ts.TILES] for s in signals], [6, 2])
        self.assertEqual([raw.features(s)[ts.TILES[::-1]] for s in signals], [2, 6])

    def test_raw_control_matches_original_router(self):
        control = old.Learner('trace')
        model = ts.Selector(False)
        for rule in ts.RULES:
            for i in range(1, 6):
                opening = ts.stream((8, i, i+1), rule, False)
                lesson = (opening, ts.LESSON, ts.target(ts.LESSON, rule))
                self.assertEqual(model.select(opening), control.select(opening))
                self.assertEqual(model.update(*lesson), control.update(*lesson))
                self.assertEqual([b.state() for b in model.branches], [b.state() for b in control.branches])
                for r in ts.RULES:
                    for case in old.CASES:
                        c = old.cues(case, r)
                        self.assertEqual(model.select(c), control.select(c))

    def test_clipping_restarts_at_each_opening(self):
        model = ts.Selector(True)
        expected = Counter()
        for i in [1, 4, 2]:
            cues = ts.stream((8, i, i+1), 'XOR', False)
            expected.update(set(old.context(cues, 'trace')))
            model.update(cues, ts.LESSON, ts.target(ts.LESSON, 'XOR'))
            self.assertEqual(model.branches[0].total, expected)


if __name__ == '__main__':
    unittest.main()
