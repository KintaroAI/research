import unittest

import numpy as np

import audit430
import trust_panel as panel
import trust_score as score


class TestTrust(unittest.TestCase):
    def test_panel(self):
        panel.controls()

    def test_score(self):
        score.controls()

    def test_repeated_queries(self):
        candidates = np.tile(np.arange(8)[::-1], (3, 1))
        actual = panel.blend(candidates, candidates)
        panel.eq(candidates, actual)
        with self.assertRaises(AssertionError):
            panel.blend(candidates, np.full_like(candidates, 7))

    def test_strict_calibration(self):
        margins = np.arange(panel.N).astype(float)
        margins[-105:] = 9999
        t = panel.calibrate(margins)
        self.assertEqual((margins > t).sum(), 0)
        margins[50] = np.nan
        with self.assertRaises(AssertionError):
            panel.calibrate(margins)

    def test_recount_rejects_random_banks(self):
        rng = np.random.default_rng(31)
        data = dict(text=rng.integers(8192, size=(4096, 128), dtype='<u2'),
                    archive=rng.integers(8192, size=(4096, 64), dtype='<u2'),
                    keys=rng.normal(size=(4096, 4, 128)).astype('f2'),
                    query=rng.normal(size=(4096, 2, 128)).astype('f2'),
                    letters=rng.random(8192) > .25, absent=rng.random((4096, 32)) > .5)
        for mode in ['Recent', 'Located', 'Wrong']:
            z = data[mode] = rng.normal(size=(4096, 32, 2)).astype('f4')
            z[:, :, 0] = abs(z[:, :, 0])
            z[:, :, 1] = -abs(z[:, :, 1])
        args = (data['query'], data['text'][:, 64:96], data['keys'], data['archive'], data['letters'])
        own, missing = (panel.lists(*args, adjacent) for adjacent in (False, True))
        for name in panel.POLICIES:
            data['Cal'+name+'List'] = missing[name][:2048]
            data['Present'+name+'List'] = own[name][2048:]
            data['Missing'+name+'List'] = missing[name][2048:]
        groups, flags = panel.qualification(data, own)
        self.assertFalse(any(flags.values()))
        audit430.rebuild(data, {'groups': groups})

    def test_full_count(self):
        rng = np.random.default_rng(4304)
        def prices(size):
            q = rng.uniform(0, 3, (*size, 32, 2)).astype('f4')
            q[..., 1] = 0
            return q
        n = panel.N
        a = {k: prices((2*n,)) for k in ('Recent', 'Wrong', 'Located')}
        a['absent'] = rng.random((2*n, 32)) > .5
        for method in panel.POLICIES:
            for stage in ('Cal', 'Present', 'Missing'):
                name = stage+method
                rows = rng.integers(0, n, (n, 8))
                if stage == 'Present':
                    rows[:, 0] = np.arange(n, 2*n)
                price = prices((n, 8))
                choice, margin = panel.choose(rows, price)
                a.update({name+'Price': price, name+'List': rows,
                          name+'Choice': choice, name+'Margin': margin})
                if stage == 'Cal':
                    a[method+'Cutoff'] = np.array(panel.calibrate(margin))
                else:
                    a[name+'Future'] = prices((n,))
        result = score.report(a)
        audit430.decision(result, *audit430.recalculate(a, result))
        result['views']['PresentMixed']['Old']['right'] += 1
        with self.assertRaises(AssertionError):
            audit430.recalculate(a, result)


if __name__ == '__main__':
    unittest.main()
