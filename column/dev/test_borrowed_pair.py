"""Synthetic checks for C99 with signed senders, duplicate and distinct groupings."""
import unittest

import numpy as np

import borrowed_pair as run
import check_borrowed_pair as check
from borrowed_pair import old


def make_layout():
    pairs = [[0, 1], [2, 3], [0, 2], [1, 2], [0, 3], [3, 7]]
    def net(demand):
        return dict(senders=pairs, rules=[dict(table='0110' if (j%2 == demand) else '1001') for j in range(6)],
                    routes=[[0, 1], [1, 3], [0, 2], [4, 5]])
    return dict(stats={'Demand': dict(net=net(True)), 'Shuffled': dict(net=net(False))})


def make_start():
    paths = []
    for i in range(2):
        rows = []
        for j in range(16):
            x, y, z, w = map(int, format(j, '04b'))
            rows.append(2*(x ^ y ^ 1 ^ i)+(z ^ w ^ i))
        paths.append(dict(pairs=[[0, 1], [2, 3]], keys=rows, table='1001',
                          tables=['0110', '1001'] if i else ['1001', '0110']))
    return dict(support=[0, 1, 2, 3], paths=paths)


def donors():
    layout, start = make_layout(), make_start()
    return [run.supply(layout, start, x) for x in run.menu(layout, 0, start)]


def ordinary():
    return np.array([p['keys'] for p in make_start()['paths']], dtype=np.int8)


class Borrow(unittest.TestCase):
    def test_signs_and_directory(self):
        entries = donors()
        self.assertEqual([x['pair'] for x in entries], [[0, 1], [0, 2], [0, 3], [1, 2], [2, 3]])
        for item in entries:
            item.update(signals=run.inspect_messages(make_start(), item))
        self.assertEqual(entries, check.available(make_layout(), make_start(), 0))
        self.assertEqual(run.options(entries)['Borrow'], [3])
        self.assertEqual(run.options(entries)['Echo'], [2, 6])
        self.assertEqual(run.options(entries)['Across'], [3, 4, 5])

    def test_grant_after_feedback(self):
        outcomes = run.learn(np.array([[0, 3, 1, 2]]), ordinary(), run.variants(donors()),
                             old.goal(1, '1000'))
        # 0000 and 0011 give the same local pair, opposite targets.
        for _, when, seen, new, *_ in outcomes[2:, :, 0]:
            self.assertEqual(when, 2)
            self.assertEqual(seen, 6)
            self.assertEqual(new & 11, 0)
        self.assertEqual(outcomes[1, 2, 0], 15)
        self.assertTrue((outcomes[2:, 0, 0] & 11 == outcomes[0, 0, 0] & 11).all())

    def test_final_report_grant(self):
        r = run.learn(np.array([[0, 3]]), ordinary(), run.variants(donors()), old.goal(1, '1000'))
        self.assertTrue((r[2:, 1, 0] == 2).all())
        self.assertFalse(r[2:, 2:4, :].any())
        self.assertTrue((r[2:, 5, 0] == r[0, 5, 0]).all())

    def test_no_contradiction(self):
        r = run.learn(np.array([[0, 1, 2, 3, 4, 5, 6, 7]]), ordinary(), run.variants(donors()),
                      old.goal(0, '0111'))
        for arr in r[2:]:
            np.testing.assert_array_equal(arr, r[0])

    def test_holdout_label_never_read(self):
        rows = np.array([[0, 3, 10, 1, 9]])
        old_labels = old.goal(2, '1000')
        new_labels = 1-old_labels
        new_labels[rows[0]] = old_labels[rows[0]]
        a = run.learn(rows, ordinary(), run.variants(donors()), old_labels)
        b = run.learn(rows, ordinary(), run.variants(donors()), new_labels)
        np.testing.assert_array_equal(a, b)

    def test_distinct(self):
        codes = np.vstack((ordinary()[0], donors()[1]['new']))
        for order in run.ORDERS:
            rows, _ = run.practice(4, order)
            y = old.goal(2, '0100')
            r = run.learn(rows, codes, [], y)
            np.testing.assert_array_equal(r, check.replay(tuple(map(check.buckets, codes)), [],
                                          check.mask(y), 4, order))

    def test_direct_reconstruction(self):
        directory = donors()
        idx = run.options(directory)['Borrow'][0]
        alternatives = [tuple(map(check.buckets, item['new'])) for item in directory]
        alternatives.insert(0, alternatives[idx-2])
        for order in run.ORDERS:
            rows, seen = run.practice(4, order)
            y = old.goal(1, '0001')
            r = run.learn(rows, ordinary(), run.variants(directory), y)
            b = check.replay(tuple(map(check.buckets, ordinary())), alternatives, check.mask(y), 4, order)
            np.testing.assert_array_equal(r, b)
            stats = run.measure(r, idx, 4, rows, seen, y, False)
            prior = {'Cross_'+key: v for key, v in stats['counts'][0].items()}
            self.assertEqual(stats, check.summarize(b, check.mask(y), 4, order, idx, prior))
            self.assertEqual(stats['counts'][1]['spent'], len(rows)*4)
            self.assertEqual(sum(x['episodes'] for x in stats['times'].values()), len(rows))


if __name__ == '__main__':
    unittest.main()
