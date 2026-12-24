"""Synthetic forecasts for the unassisted obstacle test, controls and independent replay."""
from collections import deque

import numpy as np
import pytest

import cursorblock_check as check
import cursorblock_eval as ev
import cursorblock_world as world
import square_check


def route(c, g, b):
    """Shortest route from a separate graph traversal. No known policy or forecast."""
    queue = deque([(c, "")])
    seen = {c, b}
    while queue:
        cell, path = queue.popleft()
        if cell == g:
            return path+"C"
        y, x = divmod(cell, 6)
        for ch, yy, xx in (("U", y-1, x), ("D", y+1, x), ("L", y, x-1), ("R", y, x+1)):
            new = 6*yy+xx
            if 0 <= yy < 6 and 0 <= xx < 6 and new not in seen:
                queue.append((new, path+ch))
                seen.add(new)
    raise AssertionError("Unreachable")


def scripted(paths):
    turn = 0

    def predict(history):
        nonlocal turn
        live = [p[turn] for p in paths if turn < len(p)]
        assert len(history) == len(live)
        pixels = np.zeros((len(live), 8, 64, 64), np.uint8)
        pixels[:, 4:] = history[:, -1:]
        for i, action in enumerate(live):
            if action != "?":
                x = 8+10*"UDLRC".index(action)
                pixels[i, :4, 4:12, x:x+8] = 225
        turn += 1
        return pixels

    return predict


def test_reservations_and_matched_lights():
    starts = check.trials()
    np.testing.assert_array_equal(starts, world.trials(), strict=True)
    assert len(set(map(tuple, starts[:, 1:]))) == 72
    lights = check.lights()
    np.testing.assert_array_equal(lights, ev.feedback(), strict=True)
    np.testing.assert_array_equal(lights[:72:2], lights[1:72:2])
    assert ((lights == 225).sum(axis=(-2, -1)) == 48).all()
    images = square_check.render()
    expected = np.stack([world.draw(*s) for s in starts])
    np.testing.assert_array_equal(check.render(images, starts), expected)


def test_shortest_routes_and_replay_rejections():
    starts = world.trials()
    paths = [route(*map(int, s)) for s in starts]
    data = ev.rollout(starts, scripted(paths), ev.feedback())
    assert data["hit"].tolist() == list(map(len, paths))
    images, light = square_check.render(), check.lights()
    row = check.recount_blocks(data, images, light)
    for group, size in (("block", 360), ("diagonal", 72), ("axial", 144), ("bent", 144)):
        r = row[group]
        assert r["n"] == r["shortest"] == r["collision_free"] == r["hit"] == size
        assert r["false_stays"] == r["moved"] and r["collisions"] == 0
    assert row["paired"] == dict(n=36, first=36, three=36, hit=36, different=36,
                                 collisions=0, stays=0, moved=72, false_stays=72)
    with pytest.raises(ValueError, match="history_sha256"):
        check.recount_blocks(data, images, np.roll(light, 1, axis=0))
    data["boards"][0, 1, 0] = -1
    with pytest.raises(ValueError, match="boards"):
        check.recount_blocks(data, images, light)


def test_block_bump_delayed_escape_tie_and_inclusive_deadline():
    starts = world.trials()
    # Both begin at 7 with target 0. The first has its Left move blocked.
    paths = ["L"*9+"ULC", "LUC"] + ["?"*12]*358
    data = ev.rollout(starts, scripted(paths), ev.feedback())
    assert data["hit"][:3].tolist() == [12, 3, 0]
    assert data["boards"][0, :, 0].tolist() == [7]*10+[1, 0, 0]
    assert data["boards"][1, :4, 0].tolist() == [7, 6, 0, 0]
    assert data["actions"][2, 11] == b"?"
    assert (data["origin"][0] == 168).all()
    assert (data["origin"][1, 3:] == 0).all()
    data["origin"][1, 0] = 37
    data["origin"][0, 1, :2] = 37  # midpoint tie
    images, light = square_check.render(), check.lights()
    row = check.recount_blocks(data, images, light)
    assert row["paired"] == dict(n=36, first=0, three=0, hit=1, different=0,
                                 collisions=1, stays=1, moved=1, false_stays=0)
    r = row["block"]
    assert r["collided"] == r["recovered"] == r["collision_free"] == 1
    assert r["collisions"] == 9 and r["stays"] == 8
    data["origin"][1, 3] = 1
    with pytest.raises(ValueError, match="padding"):
        check.recount_blocks(data, images, light)
