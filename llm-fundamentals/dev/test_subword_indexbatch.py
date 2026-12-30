"""F426. Small separated and tied partitions, scoring cutoffs and timed order."""
import unittest

import numpy as np
import torch

import indexbatch_tree as tree
import indexbatch_probe as task
import scale_index
import prekey_index

eq = np.testing.assert_array_equal


def placements(device, rounds):
    tied = np.ones((96, 128), dtype='f2')
    order, summary = tree.build(tied, device, rounds)
    eq(order.ravel(), np.arange(len(tied)))
    assert np.isfinite(summary).all()
    # Two equal classes, with ties within each class. The side chosen
    # first can depend on floating arithmetic. The halves must be pure.
    split = tied.copy()
    split[::2, :64] *= -1
    order, _ = tree.build(split, device, rounds)
    first, second = np.split(order.ravel(), 2)
    assert np.all(first % 2 != second % 2)
    assert (np.diff(first) == 2).all() and (np.diff(second) == 2).all()
    for n in [6, 384]:
        words = np.random.default_rng(4262).normal(size=(n, 128)).astype('f2')
        new, means = tree.build(words, device, rounds)
        eq(np.sort(new.ravel()), np.arange(n))
        assert np.isfinite(means).all() and means.shape == (2*n//3-2, 128)
        if rounds == 5:
            raw, old = scale_index.construct(prekey_index.unit(words), 'Grouped')
            eq(raw, new)
            eq(old, means)


class Controls(unittest.TestCase):
    def test_partition(self):
        placements('cpu', 5)
        placements('cpu', 2)

    def test_different_refinement(self):
        words = np.random.default_rng(4263).normal(size=(384,128)).astype('f2')
        assert not np.array_equal(tree.build(words, 'cpu', 2)[0], tree.build(words, 'cpu', 5)[0])
        with self.assertRaises(AssertionError):
            tree.halves(torch.ones((12, 6, 5)), 0)
        with self.assertRaises(AssertionError):
            tree.build(words[:11], 'cpu', 2)

    def test_margins(self):
        build = np.full(5, .25)
        elapsed = np.full(5, .50)
        assert task.decision(True, build, elapsed) == 'success'
        assert task.decision(False, build, elapsed) == 'negative'
        assert task.decision(True, build+.001, elapsed) == 'negative'
        assert task.decision(True, build, elapsed+.001) == 'negative'
        build[0] = elapsed[1] = 1
        assert task.decision(True, build, elapsed) == 'inconclusive'
        elapsed[1] = .50
        assert task.decision(True, build, elapsed) == 'success'
        ratio = np.full(5, .8)
        assert task.reduced(ratio, 64, 167, -.029) == 'success'
        assert task.reduced(ratio, 63, 175, -.029) == 'negative'
        assert task.reduced(ratio, 71, 166, -.029) == 'negative'
        assert task.reduced(ratio, 71, 175, -.03) == 'inconclusive'
        assert task.reduced(ratio+.0001, 71, 175, 0) == 'negative'
        ratio[:2] = .81
        assert task.reduced(ratio, 71, 175, 0) == 'inconclusive'

    def test_timing(self):
        for position in zip(*task.plan(), strict=True):
            self.assertEqual(set(position), set(tree.ARMS))

        def timing(arm, factor):
            t = {k: factor for k in task.STAGES}
            t.update(total=9*factor, extra=100)
            return dict(name=arm, panel={'400': t, '413': t})

        rows = [[timing(k, 1 if k == 'Batch' else 4) for k in order] for order in task.plan()]
        summary = task.timing(rows)
        eq(task.ratios(summary, 'Batch', 'Grouped', 'build'), np.full(5, .25))
        assert summary['Grouped']['median']['total'] == 72
        rows[0].reverse()
        with self.assertRaises(AssertionError):
            task.timing(rows)
        rows[0].reverse()
        rows[0][0]['panel']['400']['total'] = 1
        with self.assertRaises(AssertionError):
            task.timing(rows)


if __name__ == '__main__':
    unittest.main()
