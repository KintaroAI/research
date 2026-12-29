"""Pure NumPy contract tests. No checkpoint, torch package or GPU required."""
import unittest
from pathlib import Path
import numpy as np
import attention_replay as a


class Replay(unittest.TestCase):
    def setUp(self):
        self.z = np.random.default_rng(178).normal(size=(1307, 3, 9))

    def test_matrix_and_outputs(self):
        z = self.z[:197]
        positions = list(range(len(z)))
        r = a.evaluate(z, positions, block=16, leaf=16, beam=2)
        scores = z[:, 0] @ z[:, 1].T / 3
        tri = np.tril(np.exp(scores))
        ref = tri/tri.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(r['Full']['weights'], ref, atol=1e-14)
        for name in r:
            p = r[name]['weights']
            np.testing.assert_allclose(p.sum(-1), 1)
            self.assertEqual(np.count_nonzero(np.triu(p, 1)), 0)
            np.testing.assert_allclose(p @ z[:, 2], r[name]['output'], atol=1e-14)

    def test_invalid(self):
        self.assertEqual(forbidden(), 11)
        for bad in ([1, 1], [1, 0], [-1], [1307], [], [1.5]):
            with self.assertRaises(ValueError):
                list(a.rows(self.z, bad))

    def test_future_and_intermediate_prefix(self):
        pos = [319, 771, 1152, 1177]
        z = self.z.copy()
        z[1178:] = np.nan
        y = a.evaluate(z, pos)
        for i, t in enumerate(pos):
            r = a.evaluate(z[:t+1], [t])
            for m in a.METHODS:
                np.testing.assert_allclose(r[m]['output'][0], y[m]['output'][i], atol=1e-14)
                np.testing.assert_array_equal(r[m]['weights'][0], y[m]['weights'][i, :t+1])

    def test_exact_after_uniform_summary(self):
        z = self.z.copy()
        z[:, 1] = z[0, 1]
        r = a.evaluate(z, [1299])
        for m in ('Tree', 'Time8', 'Recent'):
            np.testing.assert_allclose(r[m]['weights'], r['Full']['weights'], atol=1e-14)
            np.testing.assert_allclose(r[m]['output'], r['Full']['output'], atol=1e-14)

    def test_plugin(self):
        alg = a.plugin(Path(__file__).with_name('attention_example.py'))
        def custom(q, mem, n):
            spans = alg(q, mem, n)
            ix = np.asarray(spans)
            masses = mem.keys(*ix.T) @ q / np.sqrt(q.size) + np.log(ix[:, 1])
            return dict(cells=spans, logits=masses)
        pos = [645, 1306]
        results = a.evaluate(self.z, pos, {'Flat': alg, 'Custom': custom})
        np.testing.assert_allclose(results['Flat']['weights'], results['Custom']['weights'], atol=1e-14)
        np.testing.assert_array_equal(results['Flat']['probes'], [16, 36])
        self.assertTrue((results['Custom']['probe_tokens'] == 128).all())

    def test_same_history_distinct_queries(self):
        z = self.z.copy()
        z[987, 0] *= -1
        p = a.evaluate(z, [986, 987], ['Full'])['Full']['weights']
        q = a.evaluate(self.z, [986, 987], ['Full'])['Full']['weights']
        np.testing.assert_array_equal(p[0], q[0])
        self.assertGreater(abs(p[1]-q[1]).sum(), .1)

    def test_api(self):
        self.assertEqual(a.parse_positions('3:17:5', 40), [3, 8, 13])
        self.assertEqual(a.parse_positions('-1:', 40), [39])
        self.assertEqual(a.parse_positions('10,19', 40), [10, 19])


def forbidden():
    idx = a.Prefix(2048, 4)
    idx.extend(np.ones((1011, 2, 4)))
    view = a.Memory(idx)
    invalid = [[(-1, 1)], [(0, 0)], [(0, 3)], [(1, 2)], [(1024, 1)],
               [(1006, 8)], [(0, 16), (0, 1)], [(3, 1), (3, 1)],
               [(view.cut, 1)], [(0.0, 1.0)], [(i, 1) for i in range(129)]]
    for cells in invalid:
        try:
            a.attend(np.ones(4), view, cells, 4)
        except ValueError:
            continue
        raise AssertionError(f'invalid selection accepted {cells}')
    return len(invalid)


if __name__ == '__main__':
    unittest.main()
