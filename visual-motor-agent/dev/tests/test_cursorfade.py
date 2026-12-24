"""Tests for the decision rule and memory at the vm-00419 fork."""
import numpy as np
import pytest

import cursorfade_train as experiment
from selfplay_train import commands


def patches(u, d, l, r, c):
    levels = np.array([u, d, l, r, c], np.float32)
    return np.broadcast_to(levels[None, :, None, None], (4, 5, 8, 8))


def test_cost_is_paid_for_the_observed_successor_only():
    m = experiment.Familiarity()
    assert not m.observe(b"a", 1).any()
    assert not m.record(b"a", "R", b"b")
    # Right is still a new command on board b.
    assert not m.observe(b"b", 2).any()
    assert m.record(b"b", "L", b"a")
    levels = m.observe(b"a", 3)
    np.testing.assert_allclose(levels, [0, 0, 0, 2.**(-1/4), 0])
    assert m.record(b"a", "R", b"a")
    assert m.observe(b"a", 4)[3] == pytest.approx(1 + 2.**(-1/4) + 2.**(-3/4))
    assert not experiment.Familiarity().observe(b"a", 5).any()


def test_memory_fades_even_while_elsewhere():
    m = experiment.Familiarity()
    m.observe(b"a", 7)
    m.record(b"a", "C", b"b")
    m.observe(b"b", 8)
    assert m.observe(b"a", 12)[4] == .5
    assert m.observe(b"a", 16)[4] == .25


def test_no_forced_override_and_no_access_to_next_board():
    pixels = patches(.14, .12, .05, .40, .10)
    fam = np.array([0., 0., 0., 1., 0.])
    assert experiment.choose(pixels, fam, .18) == ("R", "R")
    assert experiment.choose(pixels, 2*fam, .18) == ("R", "U")
    assert experiment.choose(pixels, 2*fam, 0.) == ("R", "R")
    assert experiment.choose(patches(.1, .1, .1, .1, .1), fam, .18) == ("?", "?")


def test_control_reader_matches_original_with_sub_byte_contrast():
    rng = np.random.default_rng(536)
    x = rng.random((10, 4, 5, 8, 8), dtype=np.float32)
    x[0].fill(.11)
    x[0, 3, 1, 7, 1] += 1.e-6
    expected = commands(x)
    assert expected[0] == "D"
    for p, c in zip(x, expected, strict=True):
        assert experiment.choose(p, np.full(5, 1.8), 0.) == (c, c)


def test_mid_episode_prefix_excludes_earlier_episode(monkeypatch):
    monkeypatch.setattr(experiment, "START", 2)
    prior = dict(reset=np.array([True, True]), before=np.array([[0, 2], [0, 2]]),
                 after=np.array([[0, 2], [0, 2]]), actions=np.array([b"L", b"U"]))
    m = experiment.memory_at_fork(prior)
    current = experiment.world.draw(0, 2).tobytes()
    penalties = m.observe(current, 3)
    np.testing.assert_allclose(penalties, [1+2.**(-1/4), 0, 0, 0, 0])
