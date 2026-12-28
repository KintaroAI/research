"""Small C48 controls independent of the archive."""
from fractions import Fraction
from functools import partial
from unittest import TestCase

from cue_reliability import (HALF, Observation, family, feedback, fit, forecast,
                             likelihood, metrics)
from discover_groups import compile_links
from piece_parser import PIECES
from test_variable_count import primitives


class CueReliability(TestCase):
    delta = (1, -1, 0, 0, 0)

    def test_family_ignores_repetition_and_order(self):
        self.assertEqual(family(self.delta), family((-3, 3, 0, 0, 0)))
        self.assertNotEqual(family(self.delta), family((1, -2, 0, 0, 1)))
        with self.assertRaises(ValueError):
            family((0,)*5)

    def test_observation(self):
        links = primitives()
        board = partial(compile_links, links)
        links.update({k: board(v) for k, v in PIECES.items()})
        cues = {'0': dict(winner='DI', width=2), '1': dict(winner='DH', width=2)}

        def vote(order, pick, index, hit):
            return feedback('BABAABAABAAAAAB', order, pick, index, hit, cues, board).vote

        self.assertIsNone(vote('XY', 1, 3, 1))
        with self.assertRaises(AssertionError):
            vote('XY', 1, 3, 0)
        self.assertEqual(vote('XY', 1, 7, 1), 1)
        self.assertEqual(vote('XY', 0, 7, 0), 1)
        self.assertEqual(vote('YX', 0, 7, 0), 0)

    def test_integrated_sequence(self):
        self.assertEqual(likelihood(0, 0, 3), Fraction(1, 8))
        self.assertEqual(likelihood(2, 1, 4), Fraction(1, 24))
        self.assertEqual(likelihood(3, 0, 4), Fraction(1, 8))

    def test_uninformative_edit_cannot_shift_posterior(self):
        model = fit([Observation(self.delta, None)]*9)
        self.assertEqual(model['weights'], [Fraction(1, 6)]*6)
        self.assertEqual(forecast(self.delta, model)['Words'], HALF)

    def test_controls_and_symmetry(self):
        model = fit([Observation(self.delta, 1)]*2)
        self.assertEqual(model['votes'], [[2, 0], [0, 2]]+[[0, 0]]*3)
        self.assertEqual(model['weights'], [Fraction(1, 5)]*2 + [Fraction(3, 20)]*4)
        pred = forecast(self.delta, model)
        self.assertEqual(pred['Pooled'], Fraction(3, 4))
        self.assertEqual(pred['Fixed'], Fraction(3, 4))
        self.assertEqual(pred['Words'], Fraction(3, 5))
        self.assertEqual(forecast(tuple(-x for x in self.delta), model)['Words'], 1-pred['Words'])
        self.assertEqual(forecast((0, 0, 1, -2, 1), model)['Words'], HALF)

    def test_brier(self):
        for p in (HALF, Fraction(1, 4), Fraction(3, 4)):
            for q in (HALF, Fraction(1, 4), Fraction(3, 4)):
                scores = metrics(p, q)
                self.assertEqual(scores['brier'], q*(1-p)**2 + (1-q)*p**2)
                self.assertEqual(scores, metrics(1-p, 1-q))
