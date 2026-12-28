"""C86 tests use synthetic walks and known tables only."""
from collections import Counter
from copy import deepcopy
from itertools import product
import unittest

import check_shared_pairs as audit
import shared_pairs as sp


def fixture():
    spec = dict(ring=list(range(8)), signs=[1, 1, 1, 0, 1, 0, 1, 0], order=[7, 1, 3, 0, 6, 5, 2, 4])
    walk = [tuple(map(int, f'{i ^ (i >> 1):08b}' + '0'*16)) for i in range(256)] * 4
    tests = [tuple(map(int, f'{(i+i//512) % 256:08b}{i+1:016b}')) for i in range(1024)]
    return spec, walk + tests


def fit(arm):
    spec, rows = fixture()
    net, rec = sp.train(sp.practice(rows[:1024], spec), arm, sp.lotteries('test'))
    stats, _ = sp.score(net, rec, spec, rows[1024:])
    return spec, rows, stats, rec


def review(arm, item):
    spec, rows, stats, rec = item
    audit.verify_arm('test', arm, list(map(sp.bits, rows)), spec['ring'], spec['signs'],
                     spec['order'], rec, stats)


class TestSharedPairs(unittest.TestCase):
    def test_all_genuine_rules_and_signs(self):
        genuine = set()
        for t in product('01', repeat=4):
            if t[:2] != t[2:] and t[::2] != t[1::2]:
                genuine.add(''.join(t))
        self.assertEqual(len(genuine), 10)
        for rule in genuine:
            for start in range(4):
                cell = sp.Sender(start)
                prev = start
                for j in (1, 3, 2, 0):
                    new = j ^ start
                    cell.teach(new, rule[new] != rule[prev])
                    prev = new
                result = cell.freeze()
                self.assertEqual(result['ties'], 1)
                self.assertEqual(result['table'], ''.join(str(int(t != rule[start])) for t in rule))

    def test_skip_unchanged_tie_and_lexicographic_choice(self):
        unit = sp.Sender(3)
        unit.teach(3, 1)
        self.assertEqual(unit.freeze(), dict(events=0, start=3, ties=5, misses=[0]*5, table='1110'))

    def test_callback_allows_one_report(self):
        spec, rows = fixture()
        stream = sp.practice(rows[:2], spec)
        x, feedback = next(stream)
        guess = [1] * 8
        self.assertEqual(feedback(guess), sp.targets(x, spec)[1])
        with self.assertRaises(AssertionError):
            feedback(guess)

    def test_discovery_and_shared_inference(self):
        spec, _, a, rec = fit('Demand')
        self.assertEqual(rec['guesses'][:512], ['0'*8]*512)
        self.assertEqual(rec['guesses'][512], '0'*8)
        self.assertEqual(a['errors'], [0]*8)
        self.assertEqual(a['joint'], a['conflicts'])
        self.assertEqual(a['costs']['calls'], 16)
        self.assertEqual(a['costs']['reports'], 8192)
        self.assertEqual(a['costs']['sender_reads'], 4096)
        self.assertEqual(a['costs']['teacher_bits'], 2048)
        self.assertEqual(a['costs']['stored_votes'], 64)
        self.assertEqual(a['costs']['requests'], 48)
        self.assertEqual(a['costs']['replies'], 48)
        self.assertTrue(all(q['intended'] for q in a['paths']))
        self.assertEqual({s['reversed'] for s in a['senders']}, {0, 1})
        for i, s in enumerate(a['senders']):
            self.assertEqual(len(s['subscribers']), 2)
            self.assertEqual(sum(a['flips'][i]), 1024)
            self.assertEqual(s['aligned'], 0)
        for votes in a['net']['replies']:
            self.assertEqual(sorted(votes), [1, 2, 2, 3, 3, 3])

    def test_controls_and_independent_replay(self):
        items = {arm: fit(arm) for arm in sp.ARMS}
        for arm, item in items.items():
            review(arm, item)
        stats = {a: item[2] for a, item in items.items()}
        d = stats['Demand']
        self.assertEqual(d['net']['choices'], stats['Copies']['net']['choices'])
        self.assertEqual(stats['Direct']['costs']['stored_votes'], 128)
        self.assertEqual(stats['Direct']['costs']['calls'], 8)
        self.assertEqual(stats['Direct']['costs']['teacher_bits'], 0)
        for arm in ('Private', 'Copies'):
            self.assertEqual(stats[arm]['costs']['calls'], 24)
        for i, p in enumerate(d['net']['replies']):
            self.assertEqual(Counter(p), Counter(stats['Shuffled']['net']['replies'][i]))
        self.assertTrue(all(all(p['exact'] for p in s['paths']) for s in stats.values()))
        self.assertFalse(all(p['intended'] for p in stats['Private']['paths']))
        for a in stats.values():
            self.assertTrue(all(c == 0 for c in a['errors']))

    def test_broken_history_and_substitution_are_detected(self):
        fitted = fit('Demand')
        for path in [('teaching',), ('reports',), ('probes', 'swapped')]:
            item = deepcopy(fitted)
            target = item[-1]
            for k in path:
                target = target[k]
            target[0] = ''
            with self.assertRaises(AssertionError):
                review('Demand', item)
        item = deepcopy(fitted)
        item[-2]['net']['teachers'][0] = -1
        with self.assertRaises(AssertionError):
            review('Demand', item)

    def test_constant_guesses_do_not_establish_recovery(self):
        spec, rows = fixture()
        stream = sp.practice([rows[0]]*1024, spec)
        net, rec = sp.train(stream, 'Demand', sp.lotteries('test'))
        stats, _ = sp.score(net, rec, spec, rows[1024:])
        self.assertFalse(any(p['exact'] or p['full'] for p in stats['paths']))
        self.assertTrue(all(v['ties'] == 5 for v in net['rules']))
        self.assertGreater(sum(stats['errors']), 0)

    def test_equal_calls_leave_benefit_open(self):
        _, _, a, _ = fit('Demand')
        a['joint'] = a['conflicts'] = [256]*8
        layout = {'synthetic': dict(stats={arm: deepcopy(a) for arm in sp.ARMS})}
        result = sp.decide(layout)
        self.assertTrue(result['solved'])
        self.assertFalse(result['sharing'])
        for arm in ('Shuffled', 'Private', 'Copies'):
            layout['synthetic']['stats'][arm]['costs']['sender_calls'] += 1
        self.assertTrue(sp.decide(layout)['sharing'])
        layout['synthetic']['stats']['Demand']['errors'][0] = 1
        self.assertFalse(sp.decide(layout)['sharing'])


if __name__ == '__main__':
    unittest.main()
