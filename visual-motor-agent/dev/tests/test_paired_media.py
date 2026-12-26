"""Task 00467. Synthetic game with a single gap in a five-cell wall."""
import base64
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

import mazecursor as maze
import paired_media as media


START = (0, 12, sum(1 << k for k in range(6, 11)))
PATH = [3]*5+[1, 1]+[2]*5+[4]


def sample():
    lamps = maze.strip.lights(32, 46750)[:, 0]
    states, commands, outcomes = [START], [], []
    for k, action in enumerate(PATH):
        c, g, mask = states[-1]
        commands.append(maze.frame(states[-1], action, lamps[k]))
        states.append((maze.move(c, action, mask), g, mask))
        outcomes.append(maze.frame(states[-1], action, lamps[k]))
    commands, outcomes = np.stack(commands), np.stack(outcomes)
    prefix = np.stack((commands[:4], outcomes[:4]), axis=1).reshape(1, 8, 64, 64)
    branches = np.stack([maze.frame((maze.move(0, a, START[2]), *START[1:]), a, lamps[0]) for a in range(5)])
    initial = np.repeat(maze.frame(START, 4, lamps[-1])[None], 24, axis=0)
    data = dict(history=initial[None], teacher=np.array([PATH[:8]]), future=np.array([states[1:9]]),
                starts=np.array([START]), lights=lamps[None])
    model = dict(policy=prefix, inserted=branches[None, :, None], dream=outcomes[None, :4].copy(),
                 free_policy=commands[None, :4], free=outcomes[None, :4], hit=np.array([len(PATH)]),
                 actions=np.array([PATH]), live=outcomes[None].copy(), live_policy=commands[None],
                 after=np.array([states[1:]]))
    return data, model


def test_matched_commands_and_observed_trajectory():
    data, model = sample()
    row, bank = media.trial(data, [model], 0)
    q = row["openings"][0]
    assert q["first"] == 3 and q["fixedCursor"] == 1
    assert q["next"] == q["cursor"] == [0, 0, 0, 1, 0]
    assert q["read"] == list(range(5)) and q["wrong"] == [0]*5
    assert q["fixedWrong"] == [3, 3, 3, 0, 3]
    assert row["play"]["hit"] == 13 and row["play"]["actions"] == PATH
    assert row["play"]["left"] == list(range(12, -1, -1))+[0]
    assert media.examples([row]) == [(0, "All five exact"), (0, "Longest clicked")]
    assert list(media.story([row]))[-1][1:3] == ("play", 12)
    panels = media.panels(row, bank, "insert", 1)
    np.testing.assert_array_equal(panels[2][1], maze.frame(START, 1, data["lights"][0, 0]))
    np.testing.assert_array_equal(panels[3][1], model["inserted"][0, 1, 0])
    assert panels[1][1].tobytes() == model["policy"][0, 1].tobytes()


def test_imagined_pixels_survive_a_different_light_and_real_feedback_does_not_drift():
    data, model = sample()
    # The second outcome loses its cursor and has a different action on top.
    model["dream"][0, 1, 17:24, 25:32] = 37
    model["dream"][0, 1, :16] = model["inserted"][0, 1, 0, :16]
    model["live"][0, 1] = model["dream"][0, 1]
    # The next imagined cross appears twice.
    model["dream"][0, 2, 17:24, 9:16] = data["history"][0, 0, 17:24, 9:16]
    row, bank = media.trial(data, [model], 0)
    assert row["dream"]["wrong"] == [0, 4, 1, 0]
    assert row["dream"]["cursor"] == [1, -1, -2, 4]
    assert row["dream"]["read"] == [3, 1, 3, 3]
    assert row["dream"]["actions"] == [3]*4
    feedback = media.panels(row, bank, "dream", 1)[3][1]
    np.testing.assert_array_equal(feedback[16:], model["dream"][0, 1, 16:])
    np.testing.assert_array_equal(feedback[:16], model["free"][0, 1, :16])
    np.testing.assert_array_equal(media.panels(row, bank, "dream", 2)[0][1], feedback)
    np.testing.assert_array_equal(media.panels(row, bank, "play", 2)[0][1], model["free"][0, 1])


def test_deduplicated_frames_and_smaller_gallery(monkeypatch):
    data, model = sample()
    earlier = {**model, "dream": model["dream"].copy()}
    earlier["dream"][0, 3, 42, 42] = 1
    row, bank = media.trial(data, [earlier, model], 0)
    assert len(set(row["history"])) == 1
    assert bank.core == len(bank.frames)-1
    for keep in (True, False):
        if not keep:
            monkeypatch.setattr(media, "LIMIT", 1)
        html = media.dashboard([row], [bank], [])
        d = json.loads(html.split('id="payload" type="application/json">')[1].split('</script>')[0])
        frames = np.asarray(Image.open(BytesIO(base64.b64decode(d["banks"][0])))).reshape(-1, 64, 64)
        assert bool(d["rows"][0]["earlier"]) == keep
        np.testing.assert_array_equal(frames, bank.frames[:None if keep else bank.core])
        np.testing.assert_array_equal(frames[row["play"]["result"]], model["live"][0])


def test_reject_mismatched_inputs_and_bad_terminal():
    data, model = sample()
    model["actions"][0, 1] = 2
    with pytest.raises(AssertionError):
        media.trial(data, [model], 0)
    model["actions"][0, 1] = 3
    model["hit"][0] -= 1
    with pytest.raises(ValueError, match="terminal decision"):
        media.trial(data, [model], 0)
