"""F432. Verify the switch before examining measured predictions."""
import unittest

import numpy as np

import timecheck_index as search
import timecheck_probe as score
import timecheck_panel as panel

eq = np.testing.assert_array_equal


class TestCase(unittest.TestCase):
    def test_hidden_gap(self):
        active = np.arange(288)[None]
        for gap in (0, 32):
            changed = active.copy()
            changed[:, 160-gap:160] = -1
            changed[:, 256:] = -2
            expected = np.r_[np.arange(32-gap, 160-gap), np.arange(160, 256)]
            eq(panel.known_context(active, gap)[0], expected)
            eq(panel.known_context(changed, gap)[0], expected)

    def test_conflicts(self):
        # All key coordinates have unit length. Record 100 is an excellent
        # direct match but inaccessible to Back. Record 3 has a good predecessor.
        q = np.array([[1., 0.], [1., 0.]])
        anchor = np.tile([0., 1.], (192, 1))
        prior = anchor.copy()
        prior[3] = [1., 0.]
        anchor[7] = [.8, .6]
        anchor[100] = [1., 0.]
        leaves = np.tile(np.arange(191, -1, -1, dtype='i4'), (2, 1))
        leaves = np.roll(leaves, 96, axis=1)
        a = search.affinity(anchor, q, leaves[:, :96])
        start = dict(scores=a, q=q, leaves=leaves, margin=np.array([0., .5]))
        direct, _ = search.finalists(anchor, None, start, 'Wide', .5)
        eq(direct, [[100, 7]]*2)
        checked, _ = search.finalists(anchor, prior, start, 'Back', .5)
        eq(checked, [[3, 7]]*2)
        actual, route = search.finalists(anchor, prior, start, 'Adaptive', .5)
        eq(actual, [checked[0], direct[1]])
        eq(route, [True, False])
        damaged, _ = search.finalists(anchor, prior, start, 'Broken', .5)
        eq(damaged, [[2, 7], [100, 7]])
        anchor[:] = [0., 1.]
        start['scores'][:] = 0.
        tied, _ = search.finalists(anchor, None, start, 'Wide', .5)
        eq(tied, [[0, 1]]*2)

    def test_rates(self):
        wide = np.array([-2., 1., 1., 8.])
        back = np.array([2., 9., 1., 0.])
        first = np.array([True, False, False, False])
        eq(score.expected_rate(first, wide, back), [-1., 3., 1., 6.])
        eq(score.expected_rate(~first, wide, back), [1., 7., 1., 2.])

    def test_gates(self):
        d = {'Adaptive-'+k:dict(present=[.001, .0001, .002], missing=[0., -.00099, .001])
             for k in ('Wide', 'Recent', 'Back', 'Random', 'Broken')}
        self.assertEqual(score.decide(d, 'Adaptive'), 'success')
        d['Adaptive-Random']['present'][1] = 0.
        self.assertEqual(score.decide(d, 'Adaptive'), 'inconclusive')
        d['Adaptive-Wide']['present'][0] = .00099
        self.assertEqual(score.decide(d, 'Adaptive'), 'negative')
        d['Adaptive-Wide']['present'][0] = .001
        d['Adaptive-Wide']['missing'][0] = -.001
        self.assertEqual(score.decide(d, 'Adaptive'), 'negative')
        d['Adaptive-Wide']['missing'] = [0., -.001, .001]
        self.assertEqual(score.decide(d, 'Adaptive'), 'inconclusive')


if __name__ == '__main__':
    unittest.main()
