"""C47 controls for the raw limit, paired edits and the learned choice."""
from collections import Counter
from fractions import Fraction
from functools import partial
import unittest

from ambiguous_context import (ORDERS, TOKENS, classify, edit, generate, preferred,
                               pulse, readings, reinforce, scenarios, select, tally)
from discover_groups import compile_links
from piece_parser import PIECES
from test_variable_count import primitives


class Context(unittest.TestCase):
    text = 'BABAABAABAAAAAB'
    paths = ['FFEIHI', 'MIIHI']

    def setUp(self):
        links = primitives()
        self.board = partial(compile_links, links)
        links.update({k: self.board(word) for k, word in PIECES.items()})
        self.cues = {'0': dict(target='B', winner='DI', width=2),
                     '1': dict(target='A', winner='DH', width=2)}

    def test_candidates(self):
        self.assertEqual(readings(self.text), self.paths)
        self.assertCountEqual(generate()[self.text], self.paths)
        self.assertEqual(readings('ABAB'), [])

    def test_equivalent_and_conflicting_edits(self):
        kinds = classify(self.paths, self.cues, self.board)
        self.assertEqual(len(kinds), 8)
        self.assertEqual((kinds[3], kinds[7]), ('E', 'D'))
        self.assertIsNone(edit(self.paths[1], self.cues['0'], 4, self.board))

    def test_cue_balance(self):
        self.assertEqual([preferred(self.paths, seed) for seed in (0, 1)], [1, 0])
        for favored in (0, 1, None):
            hits = [sum(pulse(favored, t, d) == 'XY' for d in range(4)) for t in (0, 1)]
            self.assertEqual(sum(hits), 4)
            self.assertEqual(max(hits), 2 if favored is None else 3)

    def test_local_feedback(self):
        weights = {k: [0]*5 for k in ORDERS}
        probs = dict.fromkeys(TOKENS, Fraction(1, 2))
        p, q = self.paths
        reinforce(weights, 'XY', p, q, 1)
        self.assertEqual(weights['XY'], [1, 2, 0, -1, -1])
        self.assertEqual(weights['YX'], [0]*5)
        reinforce(weights, 'YX', p, q, 0)
        for opts in (self.paths, self.paths[::-1]):
            self.assertEqual(select(opts, weights['XY'], probs), p)
            self.assertEqual(select(opts, weights['YX'], probs), q)
            self.assertEqual(select(opts, [0]*5, probs), q)

    def test_cue_only_changes_conflicts(self):
        p, q = self.paths
        kinds = classify(self.paths, self.cues, self.board)
        r = dict(paths=self.paths, raw=self.text, kinds=kinds,
                 choices=dict(XY=q, YX=p, Hidden=p, Mean=q, Best=p))
        self.assertEqual(Counter(t for t, c in scenarios(r, 0)), {0: 4, 1: 4})
        scores = tally(r, 0, self.cues, self.board)
        for name, counts in scores.items():
            multiplier = {'Context': 6, 'Ceiling': 6, 'Swapped': 2}.get(name, 4)
            self.assertEqual(counts['exact'], multiplier)
            self.assertEqual(counts['conflict'], multiplier*kinds.count('D'))
            self.assertEqual(counts['same'], 8*(len(kinds)-kinds.count('D')))
