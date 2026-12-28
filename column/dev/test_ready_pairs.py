"""C93. Synthetic readiness, timeout, reassignment and corruption tests only."""
import unittest
from copy import deepcopy
from random import Random

import check_hidden_logic as audit
import check_ready_pairs as verify
import hidden_logic as c90
import ready_pairs as rp
import shared_pairs as c86
from test_hidden_logic import sample


def example():
    # Exercise every input often enough on a toy walk. The probes use
    # a nonzero suffix and are disjoint from all training rows.
    spec, raw, _ = sample()
    rng, row = Random('toy'), 0
    for t in range(1024):
        if t:
            row ^= 1 << rng.randrange(8)
        raw[t] = f'{row:08b}'+'0'*16
    rows = [tuple(map(int, s)) for s in raw]
    truth = [audit.upper_values(audit.lower_values(x, spec['ring'], spec['codes']), spec['order'])
             for x in raw]
    return spec, raw, rows, truth


class Signals(unittest.TestCase):
    def test_distinct_and_wait(self):
        finder = rp.Discovery(None)
        x, labels = [0]*24, [0]*8
        self.assertFalse(finder.observe(1, x, labels, None))
        for t, p in enumerate([0, 0, 1, 2, 3, 3, 4], 2):
            x = x.copy()
            x[p] ^= 1
            old, labels = labels, labels.copy()
            for r in range(8):
                if p in (0, 1, 2, 3+(r == 7)):
                    labels[r] ^= 1
            self.assertEqual(finder.observe(t, x, labels, old), t == 8)
        self.assertEqual(finder.log, dict(tests=40, increments=32, announced=[6]*7+[8]))
        self.assertEqual(finder.counts[0][3], 2)
        self.assertEqual(finder.counts[7][3], 0)

    def test_last_scene_is_a_success(self):
        finder = rp.Discovery(None)
        x, y = [0]*24, [0]*8
        for t in range(1, 769):
            x = x.copy()
            x[t-765 if t >= 765 else 23] ^= 1
            last = y
            if t >= 765:
                y = [1-b for b in y]
            self.assertEqual(finder.observe(t, x, y, last), t == 768)
        self.assertEqual(finder.log['announced'], [768]*8)
        self.assertEqual(finder.announcements, 8)

    def test_timeout_and_no_output(self):
        spec, raw, rows, truth = example()
        rows[:1024] = [(0,)*23+(t%2,) for t in range(1024)]
        ref = c90.reference(spec)
        net, rec, timing = rp.train(c90.practice(rows[:1024], spec), 'Demand', c86.lotteries('toy'))
        self.assertTrue(timing['timeout'])
        self.assertEqual(timing['cut'], 768)
        self.assertEqual(timing['announced'], [None]*8)
        self.assertEqual(len(rec['teaching']), 256)
        self.assertFalse(any(net['seen']))
        costs = rp.costs(net, rec, timing, 'Ready')
        self.assertEqual((costs['reader_reads'], costs['sender_reads'], costs['announce_bits']), (0, 0, 0))
        self.assertEqual(costs['go_bits'], 8)
        stats, _ = rp.score(rows, spec, ref, net, rec, timing, 'Ready')
        self.assertFalse(any(p['covered'] for p in stats['probes']))
        raw = list(map(c86.bits, rows))
        truth[:1024] = [c86.bits(c90.targets(x, spec)[1]) for x in rows[:1024]]
        hits, clock = verify.events(raw, truth)
        self.assertEqual(clock, timing)
        verify.verify_arm('toy', 'Ready', 'Demand', raw, truth, ref, timing, [[0]*24]*8,
                          [[0, 1, 2, 3]]*8, rec, stats)

    def test_one_integer_per_shift(self):
        seeds = rp.GROUPS['fresh']
        layouts = {str(s): {'runs': {'Ready': {'timing': {'cut': 200+i}}}}
                   for i, s in enumerate(seeds)}
        for name in rp.SHIFTS:
            result = [rp.schedule(seeds, s, name, layouts) for s in seeds]
            self.assertEqual(sorted(x for x, s in result), list(range(200, 212)))
        for s in seeds:
            others = {int(rp.schedule(seeds, s, n, layouts)[1]) for n in rp.SHIFTS}
            self.assertEqual(others, set(seeds)-{s})
        self.assertEqual(rp.schedule(seeds, seeds[0], 'Clock', {}), (256, None))
        self.assertEqual(rp.schedule(seeds, seeds[0], 'Ready', {}), (None, None))


class Learning(unittest.TestCase):
    def test_preserve_clock(self):
        spec, _, rows, _ = example()
        for arm in rp.ARMS:
            draws = c86.lotteries('toy')
            net, rec, clock = rp.train(c90.practice(rows[:1024], spec), arm, draws, 256)
            self.assertEqual((net, rec), c86.train(c90.practice(rows[:1024], spec), arm, draws))
            self.assertEqual(clock['announced'], [None]*8)
            costs = rp.costs(net, rec, clock, 'Clock')
            for name, value in c86.costs(net, rec).items():
                self.assertEqual(costs[name], value)

    def test_prefix_independence_and_timing_cost(self):
        spec, raw, rows, truth = example()
        _, baseline = verify.events(raw, truth)
        t = baseline['cut']
        self.assertLess(t, 768)
        for arm in rp.ARMS:
            net, rec, timing = rp.train(c90.practice(rows[:1024], spec), arm, c86.lotteries('toy'))
            alt = rows[:t]+list(reversed(rows[t:1024]))
            changed, trace, signal = rp.train(c90.practice(alt, spec), arm, c86.lotteries('toy'))
            self.assertEqual(timing, baseline)
            self.assertEqual(signal, baseline)
            self.assertEqual(changed['inputs'], net['inputs'])
            self.assertEqual(rec['counts'], trace['counts'])
            cost = rp.costs(net, rec, timing, 'Ready')
            self.assertEqual(cost['idle'], sum(t-h for h in timing['announced']))
            self.assertEqual((cost['sync_bits'], cost['announce_bits'], cost['go_bits']), (28, 8, 8))
            self.assertEqual(cost['reader_reads'], 8*(1024-t-256*(arm == 'Demand')))
            self.assertEqual(len(rec['reports']), 1024)

    def test_audit_and_tampering(self):
        spec, raw, rows, truth = example()
        design = c90.reference(spec)
        hits, adaptive = verify.events(raw, truth)
        for name, fixed in [('Ready', None), ('Clock', 256), ('Shift01', 691)]:
            source = 'other' if name == 'Shift01' else None
            result, records, _ = rp.rehearse('toy', spec, rows, design, name, fixed, source)
            clocks = {'toy': adaptive, 'other': {'cut': 691}}
            timing, donor, counts, inputs = verify.clock(hits, clocks, ['toy', 'other'], 'toy', name)
            self.assertEqual((result['timing'], source), (timing, donor))
            for arm in rp.ARMS:
                rec, score = records[arm], result['stats'][arm]
                args = ('toy', name, arm, raw, truth, design, timing, counts, inputs)
                verify.verify_arm(*args, rec, score)
                bad = deepcopy(score)
                bad['probes'][-1]['errors'] += 1
                with self.assertRaises(AssertionError):
                    verify.verify_arm(*args, rec, bad)
                altered = deepcopy(rec)
                altered['reports'][timing['cut']] = 'xxxxxxxx'
                with self.assertRaises(AssertionError):
                    verify.verify_arm(*args, altered, score)

    def test_evidence_and_coverage(self):
        stats = dict(costs=dict(practice=10), errors=[0, 2, 0], live=[1],
                     paths=[dict(full=True, errors=1, support=False, exact=False),
                            dict(full=False, errors=3, support=True, exact=False),
                            dict(full=False, errors=0, support=True, exact=False)])
        total = rp.totals([dict(stats={'Demand': stats}, timing=dict(cut=20))], 'Demand')
        self.assertEqual((total['probe_wrong'], total['covered_wrong'], total['support_short']), (1, 1, 2))
        self.assertEqual((total['functional'], total['exact']), (1, 0))


if __name__ == '__main__':
    unittest.main()
