"""F301. CPU controls with no checkpoints."""
import unittest

import numpy as np

import prefix_probe
import retrieve_probe as p


def ranking():
    priority = np.array([[5, 4, 2, 6, 0, 1, 3, 7]])
    score = np.arange(8)[None].astype(float)
    np.testing.assert_array_equal(p.order(score, priority), [list(range(7, -1, -1))])
    np.testing.assert_array_equal(p.order(-score, priority), [list(range(8))])
    np.testing.assert_array_equal(p.order(score*0, priority), [[4, 5, 2, 6, 1, 0, 3, 7]])
    order = p.order(score, priority)
    score[0, 3] = 10
    updated = p.order(score, priority)
    assert updated[0, 0] == 3 and np.array_equal(order[order != 3], updated[updated != 3])
    blocks = np.arange(512).reshape(1, 8, 64)
    tail = np.full((1, 32), 1234)
    a = p.assemble(blocks, tail, np.sort(updated[:, :2], axis=1))
    assert a.tolist() == [list(range(192, 256))+list(range(448, 512))+[1234]*32]
    np.testing.assert_array_equal(p.assemble(blocks, tail, order[:, :0]), tail)
    np.testing.assert_array_equal(p.located(np.array([4*64+3]))[0, 0], [4, 7, 6, 5, 3, 2, 1, 0])


def balance():
    scores = {k:np.zeros((p.TOTAL, 8)) for k in (*p.KEYS, 'Trigram')}
    r = p.rank(scores)
    for k in p.BUDGETS:
        addr = r['Random'][:, :, :k]
        counts = (addr[..., None] == np.arange(8)).sum((0, 2))
        assert np.all(counts == k)
        assert np.array_equal(addr[:, p.TEXT::2], addr[:, p.TEXT+1::2])
        assert np.all(np.sort(r['Recent'][:, :, :k], axis=2) == np.arange(8-k, 8))
    np.testing.assert_array_equal(r['Both'][0], r['priority'].argsort(axis=1))
    assert not np.array_equal(r['Both'][0], r['Random'][0])


def crossover():
    x = np.array([[[[0., -2.], [-2., 0.]]]])
    for a, b, expected in [(x, x, [1, 2, 0, 2]), (x, x[:, :, ::-1], [1, 2, 2, 0]),
                           (x*0, x*0, [0, 0, 0, 0]), (-x, -x, [0, -2, 0, -2])]:
        np.testing.assert_array_equal([v.item() for v in p.interventions(a, b)], expected)
    addrs = np.array([[2, 7], [3, 7], [5, 6], [5, 7]])
    np.testing.assert_array_equal(p.crossed(addrs), addrs[[1, 0, 3, 2]])


def budget():
    rates = [p.rate(k) for k in (0, 1, 2, 4, 8)]
    assert [r['positions'] for r in rates] == [32, 96, 160, 288, 544]
    assert [r['exact_bytes'] for r in rates] == [56, 168, 280, 504, 952]
    assert [r['root_fetch'] for r in rates] == [0, 1024, 2048, 4096, 8192]
    assert [r['keys_scanned'] for r in rates] == [0, 8192, 8192, 8192, 0]
    assert [r['both_read_cache'] for r in rates] == [56, 16440, 16440, 16440, 8248]


class Controls(unittest.TestCase):
    def test_ranking(self):
        ranking()

    def test_crossover(self):
        crossover()

    def test_balance(self):
        balance()

    def test_rate(self):
        budget()

    def test_parts(self):
        past = np.arange(544)[None]
        p0, q = p.parts(past)
        past.fill(-1)
        assert list(q[0]) == list(range(528, 544))
        assert p0.reshape(-1).tolist() == list(range(512))

    def test_trigram(self):
        q = np.array([[0, 1, 2, 3]])
        rows = np.array([[0, 1, 2, 3], [0, 1, 2, 4], [3, 4, 4, 4], [0, 5, 2, 3]]*2)
        a = p.trigram(rows[None], q, [b'A', b'B', b'C', b'D', b'X', b'b'])
        np.testing.assert_allclose(a[0, :4], [1., 1./3, 0., 1.])

    def test_similarity(self):
        x = np.zeros((2, 2, 256), dtype='<f2')
        x[0, :, 0] = x[1, :, 1] = 1
        y = x.view('u1').reshape(2, 1024)
        s = p.similarity(y, np.tile(y, (8, 1)), y, y)
        np.testing.assert_allclose(s, np.tile([[1, -1], [-1, 1]], (1, 4)))

    def test_bootstrap(self):
        x = np.random.default_rng(0).normal(size=173)
        r = p.bootstrap(dict(a=x, b=-x))
        for key, v in [('a', x), ('b', -x)]:
            np.testing.assert_allclose(r[key]['ci95'], prefix_probe.interval(v)['ci95'], atol=1e-13)

    def test_decision(self):
        s = dict(Tail=dict(bits=4, paired=0, mean=0), Full=dict(bits=3, paired=300))
        z = {}
        for k in p.BUDGETS:
            for path in p.DETAILS:
                name = 'Both'+str(k)+path
                s[name] = dict(bits=3.5, copied_retained=150)
                z[name] = {r:{key:dict(ci95=[.01, .2]) for key in ('names', 'bits', 'cue_both')}
                           for r in ['Tail', 'Recent'+str(k)+'Exact',
                                     *[sel+str(k)+path for sel in ('Recent', 'Random', 'Fixed')]]}
        assert p.verdicts(s, z)['decision'] == 'success'
        z['Both2Read']['Recent2Exact']['bits']['ci95'][0] = 0
        assert p.verdicts(s, z)['decision'] == 'negative'
        z['Both2Read']['Recent2Exact']['bits']['ci95'][0] = .01
        s['Both2Read']['copied_retained'] = 149
        assert p.verdicts(s, z)['decision'] == 'negative'


if __name__ == '__main__':
    unittest.main()
