"""Task 00437. Geometry and state transitions for the continuing obstacle world."""
from collections import deque

import numpy as np
import pytest

import cursorblock_world as w
import cursor_world as base
import square_world as square


def test_visible_on_all_frames():
    light = square.lights(1, 19)[0]
    for obstacle in range(36):
        c, g = (obstacle+1) % 36, (obstacle+2) % 36
        draw = w.draw(c, g, obstacle)
        assert np.count_nonzero(draw != square.draw(c, g)) == 49
        r, col = divmod(obstacle, 6)
        assert (draw[17+8*r:24+8*r, 9+8*col:16+8*col] == 122).all()
        for ch in square.COMMANDS:
            frames = w.signal(c, g, obstacle, ch, light)
            expect = np.repeat(draw[None], 4, axis=0)
            x = square.X[square.COMMANDS.index(ch)]
            expect[:, 4:12, x:x+8] = light
            np.testing.assert_array_equal(frames, expect)


def test_all_boards_solvable_within_budget():
    for blocked in range(36):
        for source in set(range(36))-{blocked}:
            distance = {source: 0}
            queue = deque([source])
            while queue:
                c = queue.popleft()
                for action in "UDLR":
                    n = w.move(c, action, blocked)
                    if n not in distance:
                        distance[n] = distance[c]+1
                        queue.append(n)
            assert len(distance) == 35 and blocked not in distance
            assert max(distance.values())+1 <= 12


def test_click_on_last_turn_preserves_cursor_and_refreshes_both():
    game = w.Game()
    game.start()
    game.current = (6, 6, 7)
    game.used = 11
    c, g, b = game.act("C")
    assert (c, game.used, game.reset) == (6, 0, False)
    assert len({c, g, b}) == 3 and b != 7
    game.current = (7, 7, 6)
    game.act("C")
    assert not game.reset


def test_timeout_does_not_move_or_replace_board_early():
    game = w.Game()
    game.start()
    game.current = (8, 13, 9)
    for i in range(12):
        assert not game.reset
        assert game.act("R") == (8, 13, 9)
    assert game.reset
    with pytest.raises(RuntimeError):
        game.act("C")
    game.start()
    assert game.current[2] != 9 and not game.reset


def test_disjoint_pairs_and_layouts():
    tests = w.trials()
    assert len(set(map(tuple, tests))) == len(tests) == 360
    reserved = {(g, b) for c, g, b in tests}
    assert len(reserved) == 72
    for start in range(36):
        for on_path, pool in enumerate(w.options(start)):
            assert not reserved.intersection(pool)
            assert len(set(b for g, b in pool)) >= 2
            for goal, block in pool:
                assert len({start, goal, block}) == 3
                assert ((block, goal) in base.path(start, goal)) == bool(on_path)
    for x, y in tests[:72].reshape(36, 2, 3):
        assert tuple(x[:2]) == tuple(y[:2])
        c, g, b = x
        assert b != y[2] and base.distance(c, g) == 2
        for axis in ("UD", "LR"):
            n = [base.move(c, a) for a in axis if base.distance(base.move(c, a), g) == 1]
            assert len(n) == 1 and n[0] in (b, y[2])
