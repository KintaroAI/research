"""C59 synthetic checks. No C58 archive or evaluation labels needed."""
from copy import deepcopy
from unittest import TestCase

import torch

from cell_curiosity import Group
from live_practice import CHECKS, practice as c58_practice
from practice_timing import follow, frozen, guided, practice, verdict


class TimingTests(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)

    def test_windows(self):
        steps = range(1, 4097)
        active = lambda p: [t for t in steps if guided(p, t)]
        early = [4*i+j for i in range(16) for j in (1, 2, 3)]
        self.assertEqual(active('Early'), early)
        self.assertEqual(active('Late'), [4032+t for t in early])
        self.assertEqual(active('Periodic'), [t for t in steps if t % 4])
        self.assertEqual(active('Random'), [])
        with self.assertRaises(ValueError):
            guided('Early', 0)
        with self.assertRaises(ValueError):
            guided('Missing', 45)

    def test_only_two_labels_follow_a_shared_choice(self):
        groups = [Group(), Group()]
        baseline = deepcopy(groups)
        # Compare live votes, updates and reveal order around both switch points.
        for t in (1, 2, 3, 4, 63, 64, 65, 4032, 4033, 4036, 4095, 4096):
            x = torch.randn(8, 16)
            policy = 'Early' if t <= 65 else 'Late'
            calls = []
            before = [g.state() for g in groups]
            def answer(s, i):
                self.assertEqual(before, [g.state() for g in groups])
                calls.append((s, i))
                return (t+i+s) % 4
            out = practice(groups, policy, t, x, answer)
            self.assertEqual(calls, [(0, out['chosen']), (1, out['chosen'])])
            original = 'Random' if t in (65, 4032) else 'Periodic'
            ref = c58_practice(baseline, original, t, x, lambda s, i: (t+i+s) % 4)
            del ref['adjusted']
            self.assertEqual(out, ref)
            if t == 1:
                self.assertEqual(out['chosen'], 0)
        self.assertEqual([g.state() for g in groups], [g.state() for g in baseline])

    def test_uniform_ties_and_transitions(self):
        groups = [Group().state(), Group().state()]
        before = deepcopy(groups)
        targets = torch.tensor([[0, 0], [0, 3], [0, 0], [3, 2]])
        previous = torch.tensor([True, True, False, False])
        result, hits = frozen(groups, torch.randn(4, 16), targets, previous)
        self.assertEqual(groups, before)
        self.assertEqual(hits.tolist(), [True, False, True, False])
        self.assertEqual((result['lost'], result['gained']), (1, 1))
        self.assertEqual(result['brier'], 15/16)
        self.assertEqual(result['hits'], [[3, 0, 0, 0], [2, 0, 0, 0]])
        self.assertEqual(result['practice'], [[0]*4]*2)

    def test_lost_then_recovered_is_not_continuous(self):
        yes = torch.ones(4, dtype=torch.bool)
        a = {'64': yes, '256': torch.tensor([True, True, False, False]), '1024': yes}
        b = {'64': ~yes, '256': torch.tensor([True, False, True, False]), '1024': ~yes}
        history = follow(a, b)
        self.assertEqual(history['256']['Early'],
                         dict(both=1, early=1, random=1, neither=1, continuous=2))
        self.assertEqual(history['1024']['Early']['early'], 4)
        self.assertEqual(history['1024']['Early']['continuous'], 2)
        self.assertEqual(sum(history['1024']['Random'].values()), 0)

    def test_separate_matching_leading_and_timing(self):
        def entry(n, b):
            return {str(t): dict(correct=n, brier=b, changed=2) for t in CHECKS}
        def seed():
            return dict(runs=dict(Early=entry(3, .2), Random=entry(2, .2), Late=entry(3, .3)))
        data = [seed(), seed()]
        self.assertEqual(verdict(data), dict(match='match', sustained=True, prefer_early=True))
        data[0]['runs']['Early']['4096']['correct'] = 2
        self.assertEqual(verdict(data), dict(match='match', sustained=False, prefer_early=False))
        for i in range(2):
            data[i]['runs']['Early']['4096']['brier'] = .3
            self.assertEqual(verdict(data)['match'], ['inconclusive', 'cost'][i])
