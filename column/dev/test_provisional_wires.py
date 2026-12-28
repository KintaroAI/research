"""C108 synthetic cases, independent of the archived C86 circuits."""
from collections import Counter
from copy import deepcopy
from itertools import product
import unittest

import check_provisional_wires as check
import provisional_wires as run
from test_rival_messages import history, toy


ORDER = [4, 5, 0, 1, 2, 3, 6, 7]
COLLISION = [56, 125, 5, 27, 76, 162, 10, 177, 12, 190, 33, 41, 66, 44, 247, 46]


def synthetic(rows, ops, unit):
    states = run.c106.discover(rows, ops, 72)
    history = [check.base.mask(col) for col in zip(*(a+b for a, b in rows))]
    data = check.ref.computations(history[:8], history[8:], [p['table'] for p in unit['start']['paths']])
    for t, st in enumerate(states, 1):
        assert check.audit.checkpoint(history[:8], data, t*8) == st
    assert run.policy(states) == check.decisions(states, data)
    return states, run.policy(states)


class Trials(unittest.TestCase):
    def test_order_coupling_and_rejections(self):
        for n in range(8):
            a, b = (run.stream('toy', n, kind, set()) for kind in run.ORDERS)
            self.assertEqual([a[0], a[1][0]], [b[0], b[1][0]])
            self.assertEqual(a[1][1], b[1][b[0]])
            self.assertEqual(int(a[1][a[0]], 2) ^ int(a[1][a[0]-1], 2),
                             int(b[1][0], 2) ^ int(b[1][1], 2))
            for kind in run.ORDERS:
                banned = {a[1][0], a[1][5], b[1][1]}
                length, raw = run.stream('toy', n, kind, banned)
                rec = dict(number=n, kind=kind, frames=raw, duration=length)
                self.assertFalse(set(raw) & banned)
                check.scene_check('toy', rec, banned)
                for i in range(1, 72):
                    if (i < length) == (kind == 'Scatter'):
                        self.assertEqual((int(raw[i], 2) ^ int(raw[i-1], 2)).bit_count(), 1)
                rec['duration'] += 1
                with self.assertRaises(AssertionError):
                    check.scene_check('toy', rec, banned)

    def test_false_derivations_preserve_the_old_answer(self):
        unit = toy()
        rows, ops = history(unit, ORDER)
        trace = [rows[i] for i in COLLISION]+rows[:56]
        states, item = synthetic(trace, ops, unit)
        self.assertEqual(item['partners'], [19, 18])
        self.assertEqual(item['passed'], [False, False, True])
        a = item['actions']
        self.assertEqual(a['Instant'], [8, 88])
        self.assertEqual(a['Fresh'], [16, 407])
        self.assertEqual(a['Confirm'], [16, None])
        self.assertEqual(a['Same'], [16, None])
        self.assertEqual(a['Minimum'], [16, 407])
        valid = run.prior.profile(unit)['exact']
        self.assertNotIn(run.prior.translate(88, ORDER), valid)
        self.assertIn(run.prior.translate(407, ORDER), valid)
        self.assertEqual(states[0]['four'], 88)

    def test_paid_delay_does_not_guarantee_fresh_evidence(self):
        unit = toy()
        rows, ops = history(unit, ORDER)
        block = [rows[i] for i in COLLISION[:8]]
        _, item = synthetic(block*2+rows[:56], ops, unit)
        self.assertEqual(item['passed'], [True]*3)
        self.assertEqual(item['actions']['Confirm'], [16, 88])
        self.assertEqual(item['actions']['Fresh'], [16, 88])
        self.assertNotEqual(item['actions']['At64'][1], 88)

    def test_late_trigger_and_no_opening(self):
        unit = toy()
        rows, ops = history(unit, ORDER)
        _, blank = synthetic([rows[0]]*72, ops, unit)
        for arm in run.RULES:
            self.assertEqual(blank['actions'][arm], [16 if arm == 'At16' else 64, None])
        self.assertEqual(blank['partners'], [])
        self.assertEqual(blank['passed'], [])
        late = [rows[0]]*56 + [rows[j] for j in [0, 128, 192, 224]*4]
        _, receipt = synthetic(late, ops, unit)
        self.assertEqual(receipt['start'], 64)
        self.assertEqual(receipt['actions']['Confirm'][0], 72)
        self.assertTrue(all(receipt['passed']))
        self.assertIsNotNone(receipt['actions']['Confirm'][1])
        self.assertEqual(receipt['actions']['Confirm'], receipt['actions']['Fresh'])
        self.assertEqual(receipt['actions']['Minimum'], receipt['actions']['At64'])

    def test_original_signed_claims_checked_across_boundary(self):
        # Flipping a whole block's agreement is detectable even if the
        # second block in isolation would support a fixed complement.
        unit = toy()
        rows, ops = history(unit, ORDER)
        states = run.c106.discover([rows[j] for j in COLLISION[:8]]*2, ops, 16)
        k, witnesses = run.nomination(states[0])
        a, b = divmod(k, 28)
        coords = [616+28*a+witnesses[0], 616+28*witnesses[1]+b, 1400+k]
        for pos, j in enumerate(coords):
            altered = deepcopy(states[1])
            for flag in ('same', 'different'):
                bits = int(altered['prior'][flag], 16) | (1 << j)
                altered['prior'][flag] = format(bits, '0546x')
            proof = run.retained(k, witnesses, altered)
            self.assertEqual(proof, [u != pos for u in range(3)])

    def test_no_suffix_access_or_retry(self):
        unit = toy()
        rows, ops = history(unit, ORDER)
        prefix = [rows[j] for j in COLLISION]
        first = run.policy(run.c106.discover(prefix+rows[:56], ops, 72))
        second = run.policy(run.c106.discover(prefix+rows[44:100], ops, 72))
        self.assertEqual(first['start'], 8)
        for arm in ('Instant', 'Fresh', 'Confirm', 'Same', 'Minimum'):
            self.assertEqual(first['actions'][arm], second['actions'][arm])
        self.assertIsNone(first['actions']['Confirm'][1])
        self.assertIsNotNone(first['actions']['At64'][1])

    def test_signs_and_orders(self):
        for ours, rival in product([(0, 0), (1, 2)], [(1, 1), (2, 0)]):
            unit = toy(ours, rival, signs=(1, 0, 1, 0))
            inputs, ops = history(unit, ORDER)
            rows = inputs[4:220:3]
            _, record = synthetic(rows, ops, unit)
            acts = record['actions']
            self.assertEqual(acts['Confirm'][0], acts['Fresh'][0])
            self.assertEqual(acts['Same'][1] is None, acts['Confirm'][1] is None)

    def test_exact_margin_and_prevention_challenge(self):
        arms = {name: Counter(held=400, live=100, correct=9, wrong=0, scenes=512)
                for name in run.METHODS}
        arms['Fresh']['wrong'] = 1
        arms['Blind']['correct'] = 8
        arms['Minimum']['held'] -= 8
        yes = run.gate(arms, 400, 10, 10, 0)
        self.assertTrue(yes['passed'])
        self.assertFalse(yes['gain'])
        arms['Minimum']['held'] -= 1
        arms['Fresh']['wrong'] = 0
        arms['Confirm']['scenes'] += 1
        no = run.gate(arms, 400, 10, 10, 1)
        self.assertFalse(no['passed'])
        for k in ('challenge', 'minimum', 'preserve', 'saving'):
            self.assertFalse(no['checks'][k])


if __name__ == '__main__':
    unittest.main()
