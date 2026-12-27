"""Synthetic warning histories independent of the recorded examples."""

from copy import deepcopy
import unittest

from accumulated_error import WarningState


def constant():
    state = WarningState()
    for _ in range(131):
        state.read(1., 2.)
    return state


class Evidence(unittest.TestCase):
    def test_window_and_tie(self):
        state = WarningState()
        for _ in range(128):
            self.assertFalse(any(state.read(1., 1.)))
        for _ in range(3):
            self.assertFalse(any(state.read(8., 9.)))
        self.assertEqual(state.read(2., 2.), (1., .1/3, 4., 3.5, 0, 0))

    def test_pooled_fallback(self):
        self.assertEqual(constant().read(3., 2.), (1., .1/3, 4., 3.5, 1, 1))

    def test_clipping_latch_and_floor(self):
        state = constant()
        for _ in range(4):
            state.read(10., 12.)
            self.assertIsNone(state.first)
        state.read(10., 12.)
        self.assertEqual(state.first, 136)
        for _ in range(40):
            state.read(0., 1.)
        self.assertEqual(state.counter, 0.)
        self.assertEqual(state.first, 136)

    def test_moderate_increments_survive_a_break(self):
        state = constant()
        self.assertAlmostEqual(state.read(1.05, 2.)[3], 1.)
        self.assertAlmostEqual(state.read(1., 2.)[3], .5)
        self.assertAlmostEqual(state.read(1.05, 2.)[3], 1.5)

    def test_personal_baseline(self):
        state = constant()
        for _ in range(132):
            state.read(5., 3.)
        self.assertEqual(state.read(3., 4.)[0], 1.)
        self.assertEqual(state.read(4., 3.)[0], 3.)

    def test_forks(self):
        state = constant()
        other = deepcopy(state)
        for _ in range(7):
            other.read(3., 4.)
        self.assertIsNone(state.first)
        self.assertIsNotNone(other.first)
        self.assertEqual(state.step, 131)

    def test_invalid_losses(self):
        for value in (-.1, float('inf'), float('nan')):
            with self.assertRaises(ValueError):
                WarningState().read(0., value)
