import itertools
import unittest

import unfamiliar_messages as m
from check_unfamiliar_messages import results


class TestMessages(unittest.TestCase):
    def test_no_evidence(self):
        ops = [m.frozen('0110')]*2
        detector = m.Detector()
        for _ in range(128):
            detector.observe((0, 1, 1, 0), (1, 1), ops)
        self.assertIsNone(detector.choose())
        self.assertEqual(detector.same | detector.different, m.ALL)

    def test_repeat_inputs(self):
        detector = m.Detector()
        for a, b in itertools.product(range(2), repeat=2):
            detector.observe((a, b, 1-b, a), (a ^ b, a ^ b), [m.frozen('0110')]*2)
        self.assertIsNone(detector.choose())

    def test_no_addresses_or_signs(self):
        for order in itertools.permutations(range(4)):
            q = m.Detector()
            for a, b, c, d in itertools.product(range(2), repeat=4):
                msg = (a ^ b, c ^ d, 1 ^ a ^ c, b ^ d)
                q.observe(tuple(msg[i] for i in order), (a ^ b ^ c ^ d,)*2,
                          [m.frozen('0110'), m.frozen('1001')])
            k = m.translate(q.choose(), order)
            self.assertEqual({(1, 2, 3, 3, 2, 1)[i] for i in m.OPTIONS[k]}, {2, 3})

    def test_signal_causality(self):
        ops = [m.frozen('0110')]*2
        fixed = [((0,)*4, (0, 0))]*16
        extra = [((a, b, c, a ^ b ^ c), (a ^ b,)*2) for a, b, c in itertools.product(range(2), repeat=3)]
        state = m.discover(fixed + extra*14, ops)
        self.assertEqual(state['picks'][:3], [None]*3)
        self.assertGreater(state['first'], 16)
        self.assertIsNotNone(state['picks'][-1])

    def test_disagreement_with_every_reference(self):
        q = m.Detector()
        ops = [m.frozen('0011'), m.frozen('1010')]
        for wires in itertools.product(range(2), repeat=4):
            q.observe(wires, (0, 0), ops)
        self.assertIsNone(q.choose())

    def test_alternatives(self):
        for k in itertools.permutations(range(4)):
            self.assertEqual({m.translate(i, k) for i in range(36)}, set(range(36)))
            self.assertIsNone(m.translate(None, k))

    def test_walk(self):
        for kind in m.KINDS:
            x = m.observations('a', kind, 2, set())
            y = m.observations('a', kind, 2, {x[0]})
            self.assertEqual(len(y), 128)
            self.assertNotIn(x[0], y)
            if kind == 'Walk':
                self.assertTrue(all((int(a, 2) ^ int(b, 2)).bit_count() == 1 for a, b in zip(y, y[1:])))

    def test_votes(self):
        self.assertEqual(m.renumber([2, 3, 2, 1]), '0102')
        pair = ('0312031203120312', '0011223300112233')
        for keys in (pair, pair+('3333333333333333',), pair+('0011010111000111',)):
            y = m.old.goal(2, '1011')
            expected = results(int(m.old.BIT[y == 1].sum()), keys)
            self.assertEqual(m.transfer(keys, 2, '1011'), expected)


if __name__ == '__main__':
    unittest.main()
