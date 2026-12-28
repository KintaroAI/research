"""Synthetic checks for C88. The C86 archive is not opened by this suite."""
from copy import deepcopy
import unittest

import numpy as np

import check_transfer_pairs as audit
import transfer_pairs as t


def example():
    source = {'order': list(range(8)), 'ring': list(range(8)), 'signs': [0]*8,
              'stats': {'Direct': {'net': dict(inputs=[[0, 1, 2, 3]], routes=[[0, 1, 2, 3]],
                                             tables=['0110100110010110'])}}}
    for split, name in enumerate(t.ARMS[:2]):
        source['stats'][name] = {'net': dict(inputs=[[0, 1, 2, 3]], tables=['1001'],
            senders=[list(p) for p in t.SPLITS[split]], rules=[dict(table='1001'), dict(table='0110')],
            routes=[[0, 1]])}
    return source


def codes(start):
    return [np.array(p['keys']) for p in start['paths']] + [np.array(list(map(int, start['old'])))]


class Transfer(unittest.TestCase):
    def test_all_targets_and_transfer_groups(self):
        start = t.retained(example(), 0)
        targets = set()
        for j, group in enumerate(('Demand', 'Shuffled', 'NeitherDifferent')):
            self.assertEqual(t.group(start, j), group)
            for rule in t.RULES:
                target = t.goal(j, rule)
                self.assertEqual(''.join(map(str, target)), audit.target_masks(j, rule))
                self.assertIn(target.sum(), (4, 12))
                targets.add(tuple(target))
        self.assertEqual(len(targets), 24)
        start['paths'][1] = start['paths'][0]
        self.assertEqual(t.group(start, 0), 'Both')
        self.assertEqual(t.group(start, 1), 'NeitherSame')

    def test_correctness_is_single_use(self):
        rows = np.array([[0, 1, 2, 3]])
        x, notify = next(t.stream(rows, t.goal(1, '1110')))
        self.assertEqual(x.tolist(), [0])
        guess = np.zeros((5, 1), dtype=bool)
        self.assertFalse(notify(guess).any())
        with self.assertRaises(AssertionError):
            notify(guess)

    def test_missing_and_tied_use_observed_majority(self):
        cell = t.Votes(1, 4)
        def vote(k, y):
            cell.update(np.array([k]), np.array([bool(y)]))
        def predict(k):
            return cell.predict(np.array([k]))[0]
        self.assertFalse(predict(0))
        vote(1, 1)
        self.assertTrue(predict(0))
        vote(1, 0)
        self.assertFalse(predict(1))
        vote(2, 1)
        self.assertTrue(predict(1))
        vote(1, 0)
        self.assertFalse(predict(1))
        self.assertEqual(int(cell.loss[0]), 1)

    def test_no_held_leakage_or_table_mutation(self):
        old = example()
        start = t.retained(old, 0)
        pristine = deepcopy(start)
        rows = np.array([[0, 1, 2, 3], [1, 4, 5, 6]])
        before = t.goal(0, '1110')
        after = before.copy()
        after[7:] ^= 1
        snapshots = [t.train(len(rows), t.stream(rows, y), codes(start)) for y in (before, after)]
        for a, b in zip(*snapshots, strict=True):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(start, pristine)
        self.assertEqual(old, example())

    def test_known_conflict_and_all_sixteen(self):
        start = t.retained(example(), 0)
        # Multiple labels in one Demand bucket, exact Shuffled table.
        rows = np.arange(16).reshape(1, 16)
        target = t.goal(1, '0100')
        g, reports, choices, final, a, b, pick = t.train(1, t.stream(rows, target), codes(start))
        self.assertTrue(pick[0])
        self.assertEqual([a[0], b[0]], [4, 0])
        self.assertEqual(audit.mask(target), int(final[2, 0]))
        self.assertFalse(int(choices[0]) & 1)
        self.assertTrue(all((v & 1) == 0 for v in g[:, 0]))
        self.assertEqual(int(final[1, 0]), int(final[2, 0]))

    def test_exhaustive_subsets_and_verifier(self):
        initial = example()
        item = t.retained(initial, 0)
        masks, _ = audit.verify_start(initial, 0, item)
        for split, rule in [(0, '1110'), (1, '1000'), (2, '1011')]:
            target = t.goal(split, rule)
            expected = audit.verify_task(*masks, audit.mask(target))
            for k, n in zip(t.BUDGETS, (1820, 12870, 1820), strict=True):
                rows, seen = t.subsets(k)
                self.assertEqual(len(set(seen)), n)
                trace = t.train(n, t.stream(rows, target), codes(item))
                detail = t.measure(k, target, seen, trace)
                self.assertEqual(detail, expected[str(k)])
                self.assertEqual(detail['counts']['held'], (16-k)*n)
                self.assertEqual(detail['counts']['rare']*4, (16-k)*n)
                # Memorization is exact only if all rare rows are seen and fallback is common.
                exact = 495 if k == 12 or (k == 8 and target.sum() == 4) else 0
                self.assertEqual(detail['counts']['Direct_exact'], exact)
                if split == 0:
                    self.assertEqual(detail['counts']['right_n'], 0)
                if split == 1:
                    self.assertEqual(detail['counts']['left_n'], 0)

    def test_replay_detects_tampering(self):
        old = example()
        seed, reader, cpu = t.run_reader(('example', 0, old))
        audit.reconstruct(reader, old)
        changed = deepcopy(reader)
        changed['tasks'][0]['scores']['4']['sha256'] = 'broken'
        with self.assertRaises(AssertionError):
            audit.reconstruct(changed, old)
        changed = deepcopy(old)
        changed['stats']['Demand']['net']['rules'][0]['table'] = '0000'
        with self.assertRaises(AssertionError):
            audit.reconstruct(reader, changed)
        with self.assertRaises(AssertionError):
            t.retained(changed, 0)


if __name__ == '__main__':
    unittest.main()
