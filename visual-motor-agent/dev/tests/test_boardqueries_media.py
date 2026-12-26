"""Task 482. Keep real, alternate and paired held outcomes aligned."""
import base64
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

import boardqueries_media as media
import mazecursor as maze


def fixture():
    starts = np.array([[0, 1, 64]])
    lights = maze.strip.lights(32, 48201)[:, 0].reshape(1, 32, 8, 8)
    before = np.array([[0, 1, 64], [1, 1, 64]])
    actual = before[[1, 1]]
    actions = np.array([3, 4])
    query = np.array([1, 2])

    def pictures(states, commands):
        return np.stack([maze.frame(s, a, lights[0, j]) for j, (s, a) in enumerate(zip(states, commands))])

    next_state = actual.copy()
    next_state[-1] = [5, 3, 2]
    data = dict(game=np.zeros(2, int), step=np.arange(2), actions=actions,
                before=before, actual=actual, after=next_state, policy=pictures(before, actions),
                outcome=pictures(actual, actions), hit=actions == 4, timeout=actions < 0)
    copied = before[[0, 0]]
    q = dict(ticks=np.array([1, 2]), before=before, direction=query, after=copied,
             command=pictures(before, query), target=pictures(copied, query),
             forecast=pictures(before, query), mse=np.array([0., .01]))
    return data, dict(starts=starts, lights=lights), q


def test_both_results_before_replacement_and_branch_consequence():
    data, plan, q = fixture()
    rows, images = media.gallery(data, plan, q)
    assert images.shape == (2, 6, 64, 64)
    np.testing.assert_array_equal(images[:, 0], data["policy"])
    np.testing.assert_array_equal(images[:, 2], data["outcome"])
    np.testing.assert_array_equal(images[:, 3], q["command"])
    np.testing.assert_array_equal(images[:, 5], q["target"])
    assert rows[0]["kind"] == "Moved" and rows[0]["branch"] == "Wall"
    assert rows[1]["hit"] and rows[1]["result"] == 1 and rows[1]["next"] == 5
    assert rows[1]["copy"] == 0 and not rows[1]["exact"]
    assert media.cases(rows) == {"Copy hits wall": 0, "Live click": 1}
    assert media.decision(rows[0], images[0], 2).image.size == (1280, 720)
    q["after"][0, 0] = 1
    with pytest.raises(ValueError, match="simulator"):
        media.gallery(data, plan, q)


def test_duplicate_command_preserved_and_indexed():
    data, plan, q = fixture()
    q["direction"][0] = 3
    q["after"][0] = data["actual"][0]
    for key, name in (("command", "policy"), ("target", "outcome"), ("forecast", "outcome")):
        q[key][0] = data[name][0]
    rows, images = media.gallery(data, plan, q)
    np.testing.assert_array_equal(images[0, :3], images[0, 3:])
    assert media.cases(rows)["Same command"] == 0
    html = media.dashboard({}, rows, images, {}, np.zeros((1, 1, 64, 64), np.uint8))
    d = json.loads(html.split('id="payload" type="application/json">')[1].split("</script>")[0])
    assert d["queries"] == rows
    saved = np.asarray(Image.open(BytesIO(base64.b64decode(d["gallery"][1]))))
    np.testing.assert_array_equal(saved.reshape(6, 64, 64), images[1])


def test_three_runs_share_only_the_first_two_checkpoints(monkeypatch):
    def held(folder, previous, report):
        offset = media.RUNS.index(folder) * 30
        bank = np.zeros((1, 13, 64, 64), np.uint8)
        bank[:, 5:] = offset
        arms = {arm: {t: dict(row=1+2*j+k) for j, t in enumerate(media.TICKS)}
                for k, arm in enumerate(media.ARMS)}
        return dict(results=arms, boards=[1], tests=[2]), bank

    monkeypatch.setattr(media, "held", held)
    roots = {n: n for n in media.RUNS}
    probes, bank = media.compare(roots, None, roots)
    assert bank.shape == (1, 29, 64, 64)
    seen = set()
    for i, name in enumerate(media.RUNS):
        for arm in media.ARMS:
            for t in media.TICKS:
                row = probes["results"][name][arm][t]["row"]
                assert row not in seen or t <= 12000
                assert bank[0, row, 0, 0] == (0 if t <= 12000 else i*30)
                seen.add(row)
    assert len(seen) == 28
