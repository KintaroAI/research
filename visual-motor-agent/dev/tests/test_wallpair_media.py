"""Task 00468. Real contacts and old/new guesses against one known obstacle."""
import base64
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

import mazecursor as maze
import wallpair_media as media


def stream():
    # Walk right, bump the wall below once, step away and return for two more attempts.
    actions = [3, 3, 1, 2, 3, 1, 1, 3]
    states = [(0, 5, 1 << 8)]
    for a in actions:
        c, g, w = states[-1]
        states.append((maze.move(c, a, w), g, w))
    return dict(before=np.array(states[:-1]), after=np.array(states[1:]), actions=np.array(actions),
                hit=np.zeros(len(actions), bool), lights=maze.strip.lights(len(actions), 46891)[:, 0],
                forced=np.array(actions) == 1)


def test_repeated_wall_preserves_both_outcome_and_previous_action():
    demo = stream()
    clips = media.demonstrations(demo)
    assert len(clips) == 2
    q, bank = clips[1]
    assert q["cells"] == [1, 2, 2, 2, 3]
    assert q["repeat"] == 2 and q["walls"] == [8]
    for k, e in enumerate(q["events"]):
        j = 4+k
        assert e["tick"] == 500001+j
        assert e["forced"] == (k in (1, 2))
        assert e["forced"] == (e["supplied"] == e["actual"])
        np.testing.assert_array_equal(bank.frames[e["old"]], maze.frame(demo["before"][j], demo["actions"][j-1],
                                                                        demo["lights"][j-1]))
        np.testing.assert_array_equal(bank.frames[e["actual"]], maze.frame(demo["after"][j], demo["actions"][j],
                                                                           demo["lights"][j]))


def test_wrong_position_on_repeated_contact_is_rejected():
    demo = stream()
    demo["after"][6, 0] += 1
    with pytest.raises(AssertionError):
        media.clip(demo, 5, 2)


def fixture():
    state = (2, 5, 1 << 8)
    lamps = maze.strip.lights(32, 46892)[:, 0]
    data = dict(starts=np.array([state]), history=np.array([[maze.frame(state, 4, lamps[-1])]*24]), lights=lamps[None])
    targets = [(maze.move(2, a, state[2]), *state[1:]) for a in range(5)]
    issued = np.array([maze.frame(s, a, lamps[0]) for a, s in enumerate(targets)])
    commands = [3, 3, 3, 4]
    path = [(min(2+i, 5), *state[1:]) for i in range(5)]

    def model():
        return dict(result=issued[None].copy(), hit=np.array([4]), actions=np.array([commands]), after=np.array([path[1:]]),
                    live=np.array([[maze.frame(path[i+1], a, lamps[i]) for i, a in enumerate(commands)]]),
                    live_policy=np.array([[maze.frame(path[i], a, lamps[i]) for i, a in enumerate(commands)]]))

    old, new = model(), model()
    old["result"][0, 1, 17:24, 25:32] = 37
    new["result"][0, 2, 17:24, 17:24] = 37
    return data, [old, new]


def test_separate_board_edge_and_wall_losses():
    data, snaps = fixture()
    row, bank = media.trial(data, snaps, 0)
    assert row["kinds"] == ["Edge", "Wall", "Moved", "Moved", "Missed click"]
    assert row["games"][0]["kinds"] == ["Moved", "Moved", "Moved", "Hit"]
    assert row["predictions"][0]["cursor"] == [2, -1, 1, 3, 2]
    assert media.examples([row]) == {"Wall": (0, 1), "Wall fixed": (0, 1), "Move lost": (0, 2)}
    reports = [dict(all_five=0, inserted=dict(all=dict(exact=4), changed=dict(exact=2-i), blocked=dict(exact=i+1)),
                    dream=dict(exact_prefix=[1]*4), play=dict(clicks=1, shortest=1)) for i in range(2)]
    first, final = media.summarize([row], reports)
    assert first["Wall"]["missing"] == 1 and final["Wall"]["gained"] == 1
    assert final["Moved"]["lost"] == 1 and final["Edge"]["exact"] == 1
    html = media.dashboard(media.demonstrations(stream()), [row], [bank], [first, final])
    d = json.loads(html.split('id="payload" type="application/json">')[1].split('</script>')[0])
    frames = np.asarray(Image.open(BytesIO(base64.b64decode(d["banks"][0])))).reshape(-1, 64, 64)
    np.testing.assert_array_equal(frames, bank.frames)
    np.testing.assert_array_equal(frames[row["games"][0]["result"]], snaps[0]["live"][0])
