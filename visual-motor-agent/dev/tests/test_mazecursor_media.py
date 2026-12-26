"""Task 00463. Test visualization with a one-opening wall across the second row."""
import base64
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

import mazecursor as maze
import mazecursor_media as media


START = (0, 12, sum(1 << k for k in range(6, 11)))
PATH = [3]*5+[1, 1]+[2]*5+[4]


def sample():
    lamps = maze.strip.lights(32, 46320)[:, 0]

    def walk(actions):
        c, g, mask = START
        states = []
        for a in actions:
            c = maze.move(c, a, mask)
            states.append((c, g, mask))
        frames = np.stack([maze.frame(s, a, lamps[i]) for i, (s, a) in enumerate(zip(states, actions, strict=True))])
        return np.array(states), frames

    def model(actions):
        n = len(actions)
        states, frames = walk(actions)
        reached = n < 32
        commands = np.full((1, 32), -1, np.int8)
        commands[0, :n] = actions
        after = np.full((1, 32, 3), -1, np.int64)
        after[0, :n] = states
        live = np.zeros((1, 32, 64, 64), np.uint8)
        live[0, :n] = frames
        return dict(starts=np.array([START]), predicted=commands[:, :8], proposed=after[:, :8],
                    decoded=after[:, :8].copy(), forecast=live[:, :8].copy(), optimal=np.full((1, 8), reached),
                    hit=np.array([n if reached else 0]), actions=commands, after=after, live=live, recovery=live[:, :8])

    initial = np.stack([maze.frame(START)]*24)[None]
    recovery = initial.copy()
    recovery[0, -1] = maze.frame(START, 1, lamps[0])
    probes = dict(starts=np.array([START]), recovery_starts=np.array([START]), history=initial,
                  teacher=np.array([PATH[:8]]), future=walk(PATH[:8])[0][None], lights=lamps[None], recovery=recovery)
    return probes, [model([1]*32), model(PATH)]


def test_prefix_game_and_blocked_response():
    probes, models = sample()
    r, bank = media.example(probes, models, 0)
    assert r["length"] == 12 and r["failed"] == 1 and r["walls"] == list(range(6, 11))
    assert all(media.paired(r, mode) == 2 for mode in ("plan", "play", "retry"))
    assert media.examples([r]) == [(0, "Longest new hit")]
    assert media.checkpoint(1, probes, models[1]) == dict(tick=1, first=1, eight=1, joint=1, retry=1,
                                                         clicked=1, shortest=1)
    assert media.checkpoint(0, probes, models[0]) == dict(tick=0, first=0, eight=0, joint=0, retry=0,
                                                         clicked=0, shortest=0)
    before, after = r["models"]
    assert media.event(before["play"], 0) == "Blocked"
    assert media.event(after["play"], 12) == "Hit"
    assert after["play"]["actions"] == PATH
    np.testing.assert_array_equal(bank[after["play"]["result"]+12], models[1]["live"][0, 12])
    np.testing.assert_array_equal(bank[after["retry"]["result"]], maze.frame((1, *START[1:]), 3, probes["lights"][0, 1]))


def test_board_errors_are_relative_to_issued_commands():
    probes, models = sample()
    models[0]["forecast"][0, 0, 17:24, 9:16] = 37
    models[0]["forecast"][0, 0, 25:32, 9:16] = 37
    r, _ = media.example(probes, models, 0)
    assert r["models"][0]["plan"]["wrong"] == [2]+[0]*7
    assert r["models"][0]["play"]["wrong"] == [0]*32
    models[0]["forecast"][0, 0, :12] = models[1]["forecast"][0, 0, :12]
    with pytest.raises(AssertionError):
        media.example(probes, models, 0)


def test_distinguish_shortest_route_from_teacher_and_reject_extra_steps():
    lamps = maze.strip.lights(12, 46321)[:, 0]
    # Down and Right both reduce the distance here. The teacher prefers Right.
    assert maze.teacher(0, 35, 0) == 3
    assert media.optimal(media.trajectory([], (0, 35, 0), [1]*5+[3]*3, lamps))
    with pytest.raises(ValueError, match="Unexpected command"):
        media.trajectory([], (0, 1, 0), [3, 4, 1], lamps)
    with pytest.raises(AssertionError):
        media.trajectory([], START, [1], lamps, expected=[(6, *START[1:])])


def test_atlas_includes_history_and_unpadded_live_frames():
    p, endpoints = sample()
    r, bank = media.example(p, endpoints, 0)
    html = media.dashboard([r], [bank], [])
    data = json.loads(html.split('id="payload" type="application/json">')[1].split('</script>')[0])
    image = np.asarray(Image.open(BytesIO(base64.b64decode(data["banks"][0]))))
    frames = image.reshape(-1, 64, 8, 64).transpose(0, 2, 1, 3).reshape(-1, 64, 64)
    np.testing.assert_array_equal(frames[:24], p["history"][0])
    np.testing.assert_array_equal(frames[24:48], p["recovery"][0])
    np.testing.assert_array_equal(frames[:len(bank)], bank)
    for z, count in enumerate((32, len(PATH))):
        live = data["routes"][0]["models"][z]["play"]
        first = live["prediction"]
        np.testing.assert_array_equal(frames[first:first+count], endpoints[z]["live"][0, :count])
    assert list(media.movie([r]))[-1][2] == 31
