"""C97. Synthetic six-wire histories and subset-level voting only."""
from copy import deepcopy
from itertools import product
import unittest

import numpy as np

import check_distracting_wires as audit
import crossed_pairs as c91
import distracting_wires as run
import unfamiliar_messages as c96
from test_crossed_pairs import layout


def item(parts=(0, 1), other=('0110', '1001')):
    base = run.old.retained(layout(parts), 0)
    return dict(start=base, opposite=4, other=dict(pairs=[[4, 5], [6, 7]], tables=list(other)))


def stream(start, order):
    frames = [format(i, '08b')+'0'*16 for i in range(256)]
    ops = [c96.frozen(p['table']) for p in start['start']['paths']]
    return run.signals(start, frames, order, ops), ops


def search_full(start, order):
    rows, ops = stream(start, order)
    detector = run.Search()
    for wires, answers in rows:
        detector.observe(wires, answers, ops)
    return detector.select()


def reference(start):
    return dict(start=start['start'], circuit=c91.connect(start['start']['paths']))


def observed(start, order):
    rows, ops = stream(start, order)
    data = list(rows)[::2]
    bits = [sum((v << k) for k, v in enumerate(col))
            for col in zip(*(x+y for x, y in data), strict=True)]
    tables = [p['table'] for p in start['start']['paths']]
    return run.discover(data, ops), (bits[:6], bits[6:], tables)


class Evidence(unittest.TestCase):
    def test_each_signed_message_four_ways(self):
        for signs in product(('0110', '1001'), repeat=2):
            f = item(other=signs)
            ref = audit.columns(f)
            self.assertEqual(run.domain(f), list(zip(*ref, strict=True)))
            self.assertEqual(len(set(run.domain(f))), 32)
            self.assertEqual(run.profile(f), audit.profile(f, reference(f)))

    def test_extra_bit_can_cancel(self):
        start = item()
        opts = search_full(start, list(range(6)))
        false_pair = run.SLOTS.index((0, 4))*15+run.SLOTS.index((1, 4))
        self.assertIn(false_pair, opts['Novel'])
        self.assertIn(false_pair, opts['Echo'])
        self.assertNotIn(false_pair, opts['Twice'])
        self.assertNotIn(false_pair, opts['Both'])
        table = run.profile(start)
        self.assertIn(false_pair, table['changed'])
        self.assertIn(false_pair, table['echo'])
        self.assertNotIn(false_pair, table['exact'])
        self.assertEqual(opts['Both'], table['exact'])
        self.assertEqual(len(opts['Both']), 8)

    def test_duplicate_pairings(self):
        start = item((0, 0))
        selected = search_full(start, [4, 3, 1, 0, 5, 2])
        self.assertTrue(selected['Echo'])
        self.assertFalse(selected['Twice'])
        self.assertFalse(selected['Both'])
        self.assertEqual(run.profile(start)['exact'], [])

    def test_counters_and_corruption(self):
        for order in (list(range(6)), [3, 2, 0, 5, 4, 1]):
            states, args = observed(item(), order)
            audit.decisions(*args, states)
            corrupt = deepcopy(states)
            corrupt[-1]['picks']['Echo'] = -1
            with self.assertRaises(AssertionError):
                audit.decisions(*args, corrupt)
            states[1]['different'] = ''
            with self.assertRaises(AssertionError):
                audit.decisions(*args, states)

    def test_symmetric_assignment_translation(self):
        for j in range(12):
            order = run.shuffle('toy', 'Walk', j, 0)
            self.assertEqual(set(range(225)), {run.translate(k, order) for k in range(225)})
            self.assertEqual(len({run.clean_index(k, order) for k in range(36)}), 36)
            self.assertIsNone(run.translate(None, order))
            selected = search_full(item(), order)
            self.assertEqual(sorted(run.translate(k, order) for k in selected['Both']),
                             run.profile(item())['exact'])

    def test_prefix_isolation_and_budget(self):
        node = run.Search()
        calls = [0]*2

        def op(i):
            def invoke(a, b):
                calls[i] += 1
                return a ^ b
            return invoke

        options = [op(0), op(1)]
        fixed = [((1, 0, 1, 0, 0, 1), (1, 1))]*128
        for x, y in fixed[:4]:
            node.observe(x, y, options)
        self.assertEqual(calls, [4*240, 4*15])
        self.assertFalse(any(node.select().values()))
        self.assertEqual((node.same | node.different).bit_count(), 720)
        varied = list(stream(item(), list(range(6)))[0])
        a = run.discover(fixed, options)
        b = run.discover(fixed[:32]+varied[:96], options)
        self.assertEqual(a[:4], b[:4])
        self.assertNotEqual(a[-1], b[-1])


class Transfer(unittest.TestCase):
    def test_same_practice_draws(self):
        text, nuisance = run.practice()
        packed, inputs = audit.bank()
        self.assertEqual(text, packed)
        self.assertEqual(len(text), 8*12870)
        np.testing.assert_array_equal(inputs % 4, nuisance)

    def test_single_use(self):
        x = np.zeros((3, 8, 8), np.uint8)
        rows = np.zeros((8, 8), np.uint8)
        data = run.examples(x, rows, run.old.goal(0, '0001'))
        _, answer = next(data)
        answer(np.zeros(8, bool))
        with self.assertRaises(AssertionError):
            answer(np.zeros(8, bool))
        next(data)
        with self.assertRaises(AssertionError):
            next(data)

    def test_old_transfer_unchanged_and_mask_sensitive(self):
        spec = run.profile(item())
        masked = run.SLOTS.index((0, 4))*15+run.SLOTS.index((1, 4))
        for code in ['-', spec['cross'], spec['keys'][masked]]:
            pair = spec['base']
            old = (pair[:16], pair[16:])
            maps = [np.tile(np.array(list(map(int, p)))[:, None], (1, 4)) for p in old]
            if code != '-':
                maps.append(np.asarray(list(map(int, code))).reshape(16, 4))
            rows, _ = run.old.subsets(8)
            batch = np.stack([m[rows, run.practice()[1]] for m in maps])
            samples = []
            for i, rule in [(0, '0100'), (1, '0010'), (2, '1110')]:
                actual = run.transfer(batch, maps, i, rule)
                self.assertEqual(actual, audit.predictions(pair, code, i, rule))
                samples.append(actual['sensitive'])
                if code in ['-', spec['cross']]:
                    reference = c96.transfer(old if code == '-' else old+(code[::4],), i, rule)
                    for k in ('live', 'held', 'extra', 'fixed', 'lost', 'exact'):
                        self.assertEqual(actual[k], reference[k]*(4 if k in ('held', 'fixed', 'lost') else 1))
            if code in ['-', spec['cross']]:
                self.assertFalse(any(samples))
            else:
                self.assertTrue(any(samples))


if __name__ == '__main__':
    unittest.main()
