"""Task 481. Keep proposal strength separate from the executed command and its consequence."""
import base64
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

import mazecursor as maze
import randommoves_media as m


def fixture():
    starts = np.array([[0, 1, 64]])
    lamps = maze.strip.lights(32, 48101)[:, 0].reshape(1, 32, 8, 8)
    commands = np.array([1, 3, 4])
    proposal = np.array([3, 3, 4])
    before = starts[[0, 0, 0]]
    after = before.copy()
    before[2, 0] = after[1:, 0] = 1
    policy = np.stack([maze.frame(s, a, lamps[0, j]) for j, (s, a) in enumerate(zip(before, proposal))])
    outcome = np.stack([maze.frame(s, a, lamps[0, j]) for j, (s, a) in enumerate(zip(after, commands))])
    data = dict(before=before, actual=after, actions=commands, game=np.zeros(3, int), step=np.arange(3),
                policy=policy, outcome=outcome, hit=commands == 4, timeout=np.zeros(3, bool))
    plan = dict(starts=starts, lights=lamps)
    inject = dict(forced=np.array([1, 3, -1]), proposed=proposal)
    return data, plan, inject


def test_forced_move_and_same_direction():
    data, plan, inject = fixture()
    row = m.track(data, plan, inject, 0, (0, 3))
    images = np.asarray(Image.open(BytesIO(base64.b64decode(row["pixels"])))).reshape(3, 4, 64, 64)
    np.testing.assert_array_equal(images[:, 0], data["policy"])
    np.testing.assert_array_equal(images[:, 2], data["outcome"])
    np.testing.assert_array_equal(images[:, 3], data["outcome"])
    assert row["proposed"] == [3, 3, 4] and row["actions"] == [1, 3, 4]
    assert row["forced"] == [1, 3, -1] and row["kinds"] == ["Wall", "Moved", "Hit"]
    np.testing.assert_array_equal(images[0, 1], images[0, 3])
    assert not np.array_equal(images[0, 0], images[0, 1])
    assert np.argmax(row["powers"][0]) == 3
    assert m.scene(data, plan, row, 0).image.size == (1280, 720)
    inject["forced"][0] = -1
    with pytest.raises(AssertionError):
        m.track(data, plan, inject, 0, (0, 3))


def test_gains_and_losses_use_same_wall_command():
    probes = dict(results={run: {"Teacher": {60000: dict(correct=mask)}}
                           for run, mask in zip(m.RUNS, [[True, False, False, True], [False, True, False, True]])})
    assert m.examples(probes, "Teacher", 60000) == {"Gained": 1, "Lost": 0, "Both correct": 3, "Both wrong": 2}


def test_shared_prefix_has_only_one_set_of_pixels(tmp_path):
    starts = np.array([[0, 1, 64]])
    lights = maze.strip.lights(32, 48101)[:, 0].reshape(1, 32, 8, 8)
    prev = tmp_path/"previous"
    reports = []
    for branch in m.RUNS:
        held = {a: {} for a in m.ARMS}
        for t in m.TICKS:
            for a in m.ARMS:
                root = (prev if t <= 12000 else tmp_path/branch)/a/"eval"
                dest = root/str(1000000+t)
                dest.mkdir(parents=True, exist_ok=True)
                np.savez(root/"probes.npz", starts=starts, lights=lights)
                inserted = np.zeros((1, 5, 1, 64, 64), np.uint8)
                bad = t > 12000 and branch == "0%"
                inserted[0, 1, 0] = maze.frame([int(bad), 1, 64], 1, lights[0, 0])
                np.savez(dest/"predictions.npz", actions=[[3, 4]], hit=[2], after=[[[1, 1, 64]]*2], inserted=inserted)
                held[a][str(t)] = {k: int(not bad or k != "wall") for k, _, _ in m.FIELDS}
        reports.append(dict(held=held))
    probes, bank = m.compare(tmp_path/"5%", prev, tmp_path/"0%", reports[1], reports[0])
    assert bank.shape == (1, 21, 64, 64)
    for arm in m.ARMS:
        for t in m.TICKS:
            rows = [probes["results"][run][arm][t]["row"] for run in m.RUNS]
            assert (rows[0] == rows[1]) == (t <= 12000)
            assert np.array_equal(bank[0, rows[0]], bank[0, rows[1]]) == (t <= 12000)
    page = m.dashboard([], [], {}, probes, bank)
    d = json.loads(page.split('id="payload" type="application/json">')[1].split("</script>")[0])
    assert d["runs"] == ["0%", "5%"]
    assert d["results"]["5%"]["Teacher"]["60000"]["row"] == 20
