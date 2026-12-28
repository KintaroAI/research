"""Small synthetic C102 tests. No live archive or task feedback is required."""
from copy import deepcopy
from itertools import product
import unittest

import numpy as np

import check_rival_messages as audit
import rival_messages as run
from test_crossed_pairs import layout


def toy(own=(0, 1), other=(0, 1), signs=(0, 1, 0, 1)):
    target = run.old.retained(layout(own), 0)
    rival = run.old.retained(layout(other, signs), 0)
    rival['support'] = [v+4 for v in rival['support']]
    for path in rival['paths']:
        path['pairs'] = [[j+4 for j in pair] for pair in path['pairs']]
    return dict(start=target, rival=rival, opposite=4)


def history(unit, order):
    frames = [f'{i:08b}'+'0'*16 for i in range(256)]
    ops = [run.c96.frozen(p['table']) for p in unit['start']['paths']]
    return list(run.signals(unit, frames, order, ops)), ops


def reference(start):
    return dict(start=start, circuit=run.c91.connect(start['paths']))


class Evidence(unittest.TestCase):
    def test_full_domain_and_all_candidate_constructions(self):
        for home, away in product([(0, 1), (1, 1)], [(1, 2), (0, 0)]):
            q = toy(home, away)
            self.assertEqual(run.profile(q), audit.profile(q, reference(q['start']), reference(q['rival'])))

    def test_signed_wires_and_orientation(self):
        for other in product(range(3), repeat=2):
            for signs in [(0, 1, 0, 1), (1, 0, 1, 1)]:
                unit = toy(other=other, signs=signs)
                rows = audit.columns(unit)
                variants = run.variants(unit['rival'])
                for assignment in range(16):
                    expected = tuple(r[assignment] for r in rows[4:])
                    self.assertEqual(variants[run.variant(assignment)], expected)
                self.assertEqual(len(set(variants)), 8 if other[0] != other[1] else 4)

    def test_rival_messages_survive_disjoint_witness(self):
        spec = run.profile(toy())
        n = run.SLOTS.index((4, 6))*28 + run.SLOTS.index((4, 7))
        self.assertIn(n, spec['full']['Twice'])
        self.assertNotIn(n, spec['full']['Both'])
        self.assertTrue(spec['exact'])
        self.assertEqual(spec['full']['Both'], spec['exact'])
        self.assertEqual(spec['full']['Unique'], spec['exact'])
        self.assertEqual(spec['classes']['Both'], 1)
        self.assertGreater(spec['classes']['Twice'], 1)

    def test_copies_give_a_false_witness(self):
        spec = run.profile(toy((0, 0), (0, 0)))
        for d in (4, 5):
            n = run.SLOTS.index((0, d))*28 + run.SLOTS.index((1, d))
            self.assertIn(n, spec['full']['Both'])
            self.assertIn(n, spec['sensitive'])
            self.assertIn(n, spec['echo'])
        self.assertFalse(spec['exact'])
        self.assertGreater(spec['classes']['Both'], 1)
        self.assertFalse(spec['full']['Unique'])

    def test_reconstruct_flags_and_reject_damage(self):
        unit = toy()
        order = run.shuffle('a', 'Independent', 0, 2)
        rows, ops = history(unit, order)
        rows = rows[::2]
        states = run.discover(rows, ops)
        bits = [sum(v << i for i, v in enumerate(col)) for col in zip(*(x+y for x, y in rows))]
        args = bits[:8], bits[8:], [p['table'] for p in unit['start']['paths']]
        audit.decisions(*args, states)
        for change in ['same', 'different', 'classes', 'picks']:
            bad = deepcopy(states)
            bad[-1][change] = None
            with self.assertRaises(AssertionError):
                audit.decisions(*args, bad)

    def test_counts_and_causality(self):
        node = run.Search()
        paid = [0, 0]

        def op(i):
            def apply(a, b):
                paid[i] += 1
                return a ^ b
            return apply

        ops = [op(0), op(1)]
        rows = [((1, 0, 1, 0, 0, 1, 0, 1), (1, 1))]*128
        for x, y in rows[:4]:
            node.observe(x, y, ops)
        self.assertFalse(any(node.select()[0].values()))
        self.assertEqual(paid, [(28+784)*4, 28*4])
        self.assertEqual((node.same | node.different).bit_count(), 2184)
        data, ops = history(toy(), list(range(8)))
        a = run.discover(rows, ops)
        b = run.discover(rows[:32]+data[::3]+data[-10:], ops)
        self.assertEqual(a[:4], b[:4])
        self.assertNotEqual(a[-1], b[-1])

    def test_insertions_preserve_c97(self):
        for i in range(8):
            seed = ('x', 'Independent', 1, i)
            order = run.shuffle(*seed)
            self.assertEqual([k for k in order if k < 6], run.c97.shuffle(*seed))
            self.assertEqual(set(range(784)), {run.translate(k, order) for k in range(784)})
            self.assertIsNone(run.translate(None, order))
            unit = toy()
            rows, ops = history(unit, order)
            node = run.Search()
            for x, y in rows:
                node.observe(x, y, ops)
            self.assertEqual(sorted(run.translate(k, order) for k in node.select()[0]['Both']),
                             run.profile(unit)['exact'])


class Readout(unittest.TestCase):
    def test_recover_practice_bank(self):
        text, bank = run.practice()
        rep, indices = audit.bank()
        self.assertEqual(rep, text)
        np.testing.assert_array_equal(indices % 8, bank)
        np.testing.assert_array_equal(bank//2, run.c97.practice()[1])

    def test_feedback_held_and_live_counts_match(self):
        spec = run.profile(toy())
        pair = spec['base']
        n = run.SLOTS.index((0, 4))*28+run.SLOTS.index((1, 4))
        for code in ['-', spec['keys'][n], spec['cross']]:
            maps = [np.tile(np.array(list(map(int, p)))[:, None], (1, 8)) for p in (pair[:16], pair[16:])]
            if code != '-':
                maps.append(np.asarray(list(map(int, code))).reshape(16, 8))
            rows, _ = run.old.subsets(8)
            inputs = np.stack([m[rows, run.practice()[1]] for m in maps])
            for group, rule in [(0, '0100'), (1, '1000'), (2, '1101')]:
                counts = run.transfer(inputs, maps, group, rule)
                self.assertEqual(counts, audit.predictions(pair, code, group, rule))
                six = [m[:, ::2] for m in maps]
                old = np.stack([m[rows, run.c97.practice()[1]] for m in six])
                prev = run.c97.transfer(old, six, group, rule)
                for k, v in counts.items():
                    self.assertEqual(v, prev[k]*(2 if k in ('held', 'fixed', 'lost') else 1))


if __name__ == '__main__':
    unittest.main()
