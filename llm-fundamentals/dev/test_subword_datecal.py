import unittest
import numpy as np

import audit419
import datecal_probe as p


class TestCalibration(unittest.TestCase):
    def test_gates(self):
        p.controls()

    def test_scores(self):
        rng = np.random.default_rng(4192)
        source = rng.normal(size=(100, 1024))
        for k in (0, 1):
            scores = source.copy()
            tags = p.labels(k)
            wrong = p.placebo()
            scores[:, tags] = scores[:, tags]*2+20
            leaders = p.adjust(scores, tags, wrong)
            for mode, arr in zip(('Center', 'Standard', 'Margin'),
                                 audit419.transform(scores, tags), strict=True):
                p.eq(leaders[mode], arr.argmax(1))
            p.eq(leaders['Wrong'], audit419.transform(scores, wrong)[1].argmax(1))
            self.assertTrue((tags[scores.argmax(1)]).all())

    def test_empty_range(self):
        with self.assertRaises(AssertionError):
            p.group_stats(np.ones((2, 1024)), p.labels(1))

    def test_matching(self):
        ids = np.arange(2048*64).reshape(2048, 64)
        pair = {'old': ids.copy(), 'middle': ids.copy()}
        pair['old'][::2, 0] += 1
        target = np.arange(2048)[:, None] % 1024
        shape = (2, 2048, 4)
        a = np.arange(2)[:, None, None]
        best = (target+(target % 2 != a)) % 1024
        other = (target+(target % 2 == a)) % 1024
        idx = {k: np.broadcast_to(value, shape) for k, value in [
            ('BestOld', best), ('BestMiddle', other), ('Center', best),
            ('Raw', other), ('Margin', best), ('Wrong', other),
            ('Refresh', target), ('Standard', target)]}
        report = p.summary(idx, pair, ids)
        self.assertEqual(report['decision'], 'success')
        self.assertEqual(report['views']['StandardOld']['joint'], 4096)
        self.assertEqual(report['views']['StandardMiddle']['joint'], 8192)
        self.assertEqual(report['views']['RawOld']['top'], 0)
        audit419.decision(report, *audit419.summarize(idx, ids, pair, report))
        report['views']['RawMiddle']['middleWins'] = 0
        with self.assertRaises(AssertionError):
            audit419.summarize(idx, ids, pair, report)


if __name__ == '__main__':
    unittest.main()
