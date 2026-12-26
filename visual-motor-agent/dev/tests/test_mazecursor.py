"""Boundary, shortest-path, lamp and held-layout checks for task 00463."""
import random

import numpy as np
import pytest

import eight
import mazecursor as maze
from mazecursor_data import horizons, stats
from mazecursor_replay import segment
from mazecursor_train import START, STOP, CHECKS
import square_world


def test_walls_edges_click_and_ties():
    mask = 1 << 2
    assert maze.move(1, 3, mask) == 1
    assert maze.move(6, 2, mask) == 6
    assert maze.move(1, 4, mask) == 1
    assert maze.distances(5, mask)[0] == 7
    assert maze.teacher(0, 5, mask) == 3
    assert maze.teacher(1, 5, mask) == 1
    assert maze.teacher(5, 5, mask) == 4
    with pytest.raises(ValueError):
        maze.teacher(0, 35, (1 << 1) | (1 << 6))


def test_shortcut_rejection():
    assert maze.preserves(maze.ALL ^ (1 << 2), 0, 5, 7)
    assert not maze.preserves(maze.ALL, 0, 5, 7)


def test_every_length_and_held_mask():
    rng = random.Random(574)
    exclude = set()
    for n in range(8, 21):
        for s in (0, 7, 14):
            (c, g, mask), path = maze.layout(rng, s, n, exclude)
            assert mask not in exclude
            exclude.add(mask)
            assert c == s and len(path) == n
            assert 6 <= mask.bit_count() <= 10
            assert abs(c//6-g//6)+abs(c % 6-g % 6) < n
            assert maze.collisions(path, mask)
            d = maze.distances(g, mask)
            assert [d[u] for u, _ in path] == list(range(n, 0, -1))
            assert maze.move(*path[-1], mask) == g


def test_vision_and_command_compatibility():
    light = square_world.lights(1, 135)[0, 0]
    for a in range(5):
        previous = eight.frame((13, 15, 35), a, light)
        now = maze.frame((13, 15, 1 << 35), a, light)
        np.testing.assert_array_equal(previous, now)
        assert eight.actions(now) == a


def test_collision_is_followed_by_recovery_and_trials_do_not_leak():
    cases, held = maze.held_layouts(4)
    p = maze.probes(cases)
    assert len(p["starts"]) == 12
    assert set(p["starts"][:, 2]) <= held
    for i, state in enumerate(p["recovery_starts"]):
        after = p["recovery"][i, -1]
        np.testing.assert_array_equal(after[16:], p["recovery"][i, -2, 16:])
        c, g, mask = state
        a = int(eight.actions(after))
        assert maze.move(c, a, mask) == c
        assert maze.teacher(c, g, mask) != a
    d = maze.stream([22, 28, 17], 1200, held)
    np.testing.assert_array_equal(d["before"][1:], d["after"][:-1])
    assert not set(d["after"][:, 2]) & held
    assert list(d["actions"][:2]) == [1, 4]
    assert np.array_equal((d["before"] == d["after"]).all(axis=1), d["failed"])
    assert stats(d)["full_groups"] >= 6
    for i in np.flatnonzero(d["failed"][:-1]):
        assert d["actions"][i+1] == maze.teacher(*d["before"][i])
    d["failed"][:] = False
    with pytest.raises(ValueError):
        stats(d)


def test_every_cut_preserves_outstanding_examples():
    data = maze.stream([22, 28, 17], 65, set())
    tail = np.random.default_rng(888).integers(256, size=(31, 64, 64), dtype=np.uint8)
    joined = np.concatenate([tail, maze.render(data)])
    for index in (0, 1, 7, 30, 31, 32, 63):
        np.testing.assert_array_equal(segment(tail, data, index, 2), joined[index:index+33])
    with pytest.raises(ValueError):
        segment(tail, data, 64, 2)
    assert START == 500000 and STOP == 1000000 and len(CHECKS) == 6


def test_command_at_click_is_still_predictable():
    h = np.zeros(10, bool)
    h[7] = True
    assert horizons(h) == dict(windows=3, uninterrupted=0, commands=1)
