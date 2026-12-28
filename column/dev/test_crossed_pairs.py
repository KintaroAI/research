"""C91 synthetic checks of all signs, frozen composition, selection and reconstruction."""
from copy import deepcopy
from itertools import product
import unittest

import numpy as np

import check_crossed_pairs as review
import crossed_pairs as test
from test_transfer_pairs import example


def layout(parts=(0, 1), signs=(1, 0, 1, 0)):
    original = example()
    rules = ['0110', '1001']
    for i, name in enumerate(('Demand', 'Shuffled')):
        net = original['stats'][name]['net']
        net['senders'] = [list(p) for p in test.old.SPLITS[parts[i]]]
        u, v = signs[2*i:2*i+2]
        net['rules'] = [dict(table=rules[u]), dict(table=rules[v])]
        net['tables'] = [rules[u ^ v]]
    return original


def signals(parts=(0, 1)):
    start = test.old.retained(layout(parts), 0)
    circuit = test.connect(start['paths'])
    return test.messages(start, circuit)


class Crossing(unittest.TestCase):
    def test_signed_messages_and_every_pairing(self):
        for i, j in product(range(3), repeat=2):
            for signs in product((0, 1), repeat=4):
                q = test.old.retained(layout((i, j), signs), 0)
                circuit = test.connect(q['paths'])
                if i == j:
                    self.assertIsNone(circuit)
                    continue
                circuit.update(test.meanings(q, circuit))
                self.assertEqual(circuit, review.circuit(q, [i, j]))
                self.assertEqual(sorted(circuit['pairs']), [list(v) for v in test.old.SPLITS[3-i-j]])
                self.assertEqual(set(circuit['cross']), set(range(4)))
                self.assertEqual(set(circuit['original']), {0, 3})

    def test_links_use_addresses_and_tables(self):
        paths = test.old.retained(layout(), 0)['paths']
        expected = test.connect(paths)
        for swap_a, swap_b in product((0, 1), repeat=2):
            permuted = deepcopy(paths)
            for flip, path in zip((swap_a, swap_b), permuted, strict=True):
                if flip:
                    path['pairs'].reverse()
                    path['tables'].reverse()
                    path['keys'] = [2*(x%2)+x//2 for x in path['keys']]
            self.assertEqual(test.connect(permuted)['cross'], expected['cross'])
        paths[0]['table'] = '0000'
        self.assertTrue(all(x < 2 for x in test.connect(paths)['cross']))

    def test_only_messages_and_single_report(self):
        rows, _ = test.old.subsets(4)
        codes = signals()
        target = test.old.goal(2, '1000')
        raw, feedback = next(test.stream(rows, codes, target))
        self.assertEqual(raw.shape, (4, len(rows)))
        self.assertTrue(np.all((0 <= raw) & (raw < 4)))
        guess = np.zeros((3, len(rows)), dtype=bool)
        np.testing.assert_array_equal(feedback(guess)[0], target[rows[:, 0]] == 0)
        with self.assertRaises(AssertionError):
            feedback(guess)

    def test_no_held_labels(self):
        rows = np.array([[0, 1, 2, 3], [1, 2, 3, 7]])
        target = test.old.goal(2, '1110')
        changed = target.copy()
        changed[8:] ^= 1
        keys = signals()
        a, b = [test.train(2, test.stream(rows, keys, y), keys) for y in (target, changed)]
        np.testing.assert_array_equal(a, b)

    def test_all_rows_identify_new_pair_and_muting_cost(self):
        rows = np.arange(16).reshape(1, 16)
        keys = signals()
        target = test.old.goal(2, '0001')
        result = test.train(1, test.stream(rows, keys, target), keys)
        self.assertEqual(result[15:18, 0].tolist(), [0, 2, 0])
        self.assertEqual(result[18:22, 0].tolist(), [4, 4, 0, 4])
        self.assertEqual(int(result[13, 0]), review.mask(target))
        self.assertEqual(int(result[12, 0]), int(result[14, 0]))
        for flip in result[24:26, 0]:
            self.assertEqual((int(flip) ^ review.mask(target)).bit_count(), 8)

    def test_subsets_and_unchanged_fallback(self):
        for parts in [(2, 0), (2, 2)]:
            codes = signals(parts)
            eligible = len(codes) == 4
            d, s = (review.fixed_keys(code) for code in codes[:2])
            cross, plain = (map(review.fixed_keys, codes[2:]) if eligible else (None, None))
            for split in range(3):
                target = test.old.goal(split, '1101')
                reference = review.verify_task(d, s, cross, plain, review.mask(target))
                for k in test.old.BUDGETS:
                    rows, seen = test.old.subsets(k)
                    tr = test.train(len(rows), test.stream(rows, codes, target), codes)
                    actual = test.measure(target, seen, k, tr, eligible)
                    self.assertEqual(actual, reference[str(k)])
                    np.testing.assert_array_equal(tr[12], tr[14])
                    if not eligible or split in parts:
                        np.testing.assert_array_equal(tr[12], tr[13])
                        self.assertFalse(np.any(tr[10]))

    def test_replay_and_corruption(self):
        source = layout()
        before = deepcopy(source)
        _, previous, _ = test.old.run_reader(('synthetic', 0, source))
        _, item, _ = test.run_reader(('synthetic', 0, source))
        self.assertEqual(before, source)
        test.compare_prior(item, previous)
        review.review(item, source, previous)
        corrupted = deepcopy(item)
        corrupted['circuit']['links'][0][1] = 2
        with self.assertRaises(AssertionError):
            review.review(corrupted, source, previous)
        item['tasks'][0]['scores']['8']['sha256'] = 'invalid'
        with self.assertRaises(AssertionError):
            review.review(item, source, previous)


if __name__ == '__main__':
    unittest.main()
