import unittest

import balanced_groups as bg
import frozen_tiles as f


class TestGroups(unittest.TestCase):
    def test_no_reward_defaults_first(self):
        for order in (bg.PAIRS, bg.PAIRS[::-1]):
            records = bg.bind(order, {k: [0, 0] for k in bg.CUES})
            self.assertEqual(records['learned'], records['first'])
            self.assertEqual(records['first'], {'u': order[0], 'v': order[0]})

    def test_feedback_only(self):
        scores = {'u': [5, 0], 'v': [0, 5]}
        flipped = {'u': [0, 5], 'v': [5, 0]}
        a = bg.bind(bg.PAIRS, scores)
        b = bg.bind(bg.PAIRS[::-1], flipped)
        self.assertEqual(a['learned'], b['learned'])
        self.assertEqual(a['reversed'], bg.bind(bg.PAIRS, flipped)['learned'])
        self.assertNotEqual(a['learned'], a['reversed'])

    def test_different_positions(self):
        table = {'u': 'BA', 'v': 'AB'}
        self.assertEqual(bg.expand('CAB', table, 'uyx'), ['BA','A','C'])
        self.assertEqual(bg.expand('CAB', table, 'zvx'), ['B','AB','C'])

    def test_contexts_identifiable(self):
        for mark in f.MARKS:
            tile = '0' * mark + '2' + '0' * (35-mark)
            outcomes = [f.transform(tile, q.replace('g', pair), range(36))
                        for q in bg.CONTEXTS for pair in bg.PAIRS]
            self.assertEqual(len(set(outcomes)), 6)

    def test_crossed_assignments(self):
        _, d = f.prepare(0)
        d.update(choice=''.join('ABC'[d['cipher'].index(t)] for t in 'xyz'),
                 lessons=[(cue, '2' + '0'*35) for cue in 'uuvv'])
        keys = [dict(zip('uv', pair)) for pair in (bg.PAIRS, bg.PAIRS[::-1])]
        for order in bg.PAIRS, bg.PAIRS[::-1]:
            for key in keys:
                scores, trace = bg.train(d, order, key)
                self.assertEqual(sum(t[1] for t in trace), 2)
                self.assertEqual(bg.bind(order, scores)['learned'], key)
