"""Tasks 00474–00477. Real feedback, branch traces and matched examples."""
import base64
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

import mazeplan_media as media
import mazecursor as maze


def sample(arms=("greedy", "veto")):
    state = (0, 1, 1 << 6)
    lamp = np.full((8, 8), 220, np.uint8)
    data = dict(starts=np.array([state]), history=np.tile(maze.frame(state), (1, 24, 1, 1)),
                lights=np.tile(lamp, (1, 32, 1, 1)))
    raw = {}
    for arm in arms:
        shape = (1, 32, 5, media.HORIZONS[arm])
        greedy = arm == "greedy"
        model = raw[arm] = dict(branches=np.full(shape, -1, np.int8), cursors=np.full(shape, -9, np.int8),
                                goals=np.full(shape, -9, np.int8), policy=np.zeros((1, 32, 64, 64), np.uint8),
                                results=np.zeros((1, 32, 64, 64), np.uint8), hit=np.array([0 if greedy else 2]),
                                actions=np.full((1, 32), -1, np.int8), after=np.full((1, 32, 3), -1, np.int64))
        if arm == "value":
            model["values"] = np.zeros((1, 32, 5), np.float32)
        start = state
        for k, a in enumerate([1]*32 if greedy else [3, 4]):
            proposal = 1 if not k else a
            image = maze.frame(start, proposal, lamp)
            if proposal != a:
                x = maze.strip.X[a]
                image[4:12, x:x+8] = 120
            model["policy"][0, k] = image
            for cmd in {a, proposal} if arm in ("veto", "greedy") else range(5):
                model["branches"][0, k, cmd] = cmd
                model["cursors"][0, k, cmd] = maze.move(start[0], cmd, start[2])
                model["goals"][0, k, cmd] = 1
            if arm == "value":
                model["values"][0, k, a] = .75
            start = (maze.move(start[0], a, start[2]), *start[1:])
            model["actions"][0, k] = a
            model["after"][0, k] = start
            model["results"][0, k] = maze.frame(start, a, lamp)
    return data, raw


def test_replay_rejected_direction_and_terminal_click():
    data, raw = sample()
    row, bank = media.trial(data, raw, 0)
    q = row["tracks"]["veto"]
    assert q["proposed"] == [1, 4] and q["actions"] == [3, 4]
    assert q["plans"][0] == [[], [[1, 0, 1]], [], [[3, 1, 1]], []]
    action, forecast, actual = media.boards(row, bank, q, 0)
    np.testing.assert_array_equal(action, maze.frame(data["starts"][0], 3, data["lights"][0, 0]))
    np.testing.assert_array_equal(forecast, actual)
    assert not np.array_equal(action[16:], forecast[16:])
    assert media.recount([row], "veto") == dict(solved=1, shortest=1, decisions=2, wall=0, edge=0, miss=0,
                                               repeats=0, overrides=1, exact=1, scored=1, forecasts=5)
    assert media.recount([row], "greedy")["repeats"] == 31
    raw["veto"]["cursors"][0, 0, 3, 0] = 0
    with pytest.raises(ValueError, match="cursor"):
        media.trial(data, raw, 0)


def test_paired_examples_swap_and_cost():
    row, _ = media.trial(*sample(), 0)
    for a, b, label in (("greedy", "veto", "Click gained"), ("veto", "greedy", "Click lost")):
        pairs, examples = media.compare([row], a, b)
        assert pairs["different"] == 1 and examples[label] == (0, 0)
    assert media.compare([row], "greedy", "veto")[1]["Block avoided"] == (0, 0)
    assert list(media.featured({})) == [("Example", 0, 0)]
    row, _ = media.trial(*sample(("four", "eight", "value")), 0)
    assert row["tracks"]["value"]["values"][0][3] == .75
    assert media.recount([row], "eight")["forecasts"] == 2*(1+5*15)
    assert media.recount([row], "four")["forecasts"] == 2*(1+5*7)


def test_branch_ends_on_click_using_pre_action_positions():
    assert media.branch_label([(3, 1, 1), (4, -1, -1), (3, 3, 2)], 0, 1) == "R C"
    assert media.branch_label([(4, 2, 2), (4, 6, 9), (0, 0, 9)], -1, -1) == "C C"


@pytest.mark.parametrize(("experiment", "arms"), [
    (459, ["greedy", "veto"]), (460, ["veto", "five"]),
    (461, ["five", "four", "eight"]), (462, ["four", "value"])])
def test_shared_viewer_preserves_raw_outputs_and_all_pairings(experiment, arms):
    inputs = sample(arms)
    row, bank = media.trial(*inputs, 0)
    scores = {arm: {**dict.fromkeys(media.FIELDS, 0), **media.recount([row], arm)} for arm in arms}
    report = dict(experiment=experiment, arms=arms, scores=scores)
    media.verify([row], report)
    pairs, examples = media.comparisons([row], report)
    page = media.dashboard([row], [bank], report, pairs, examples)
    d = json.loads(page.split('id="payload" type="application/json">')[1].split("</script>")[0])
    assert d["arms"] == arms and len(d["pairs"]) == len(arms)*(len(arms)-1)
    strip = np.asarray(Image.open(BytesIO(base64.b64decode(d["banks"][0])))).reshape(-1, 64, 64)
    for arm in arms:
        q = d["rows"][0]["tracks"][arm]
        n = len(q["actions"])
        np.testing.assert_array_equal(strip[q["result"]], inputs[1][arm]["results"][0, :n])
        np.testing.assert_array_equal(strip[q["policy"]], inputs[1][arm]["policy"][0, :n])
    scores[arms[0]]["scored"] += 1
    with pytest.raises(ValueError, match="scored"):
        media.verify([row], report)
