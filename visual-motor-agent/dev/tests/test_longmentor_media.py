"""Task 480. Preserve resumed games, command frames and all stationary consequences."""
import base64
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

import longmentor_media as m
import mazecursor as maze


def test_live_frames_and_boundary_selection():
    starts = np.array([[0, 1, 64]])
    lamps = maze.strip.lights(32, 48000)[:, 0].reshape(1, 32, 8, 8)
    commands = np.array([1, 3, 4])
    before = starts[[0, 0, 0]]
    after = before.copy()
    before[2, 0] = after[1:, 0] = 1
    policy = np.stack([maze.frame(s, a, lamps[0, j]) for j, (s, a) in enumerate(zip(before, commands))])
    outcome = np.stack([maze.frame(s, a, lamps[0, j]) for j, (s, a) in enumerate(zip(after, commands))])
    data = dict(before=before, actual=after, actions=commands, game=np.zeros(3, int), step=np.arange(3),
                policy=policy, outcome=outcome, hit=commands == 4, timeout=np.zeros(3, bool))
    plan = dict(starts=starts, lights=lamps)
    assert "Moved after a collision" in m.cases(data, 0, 3)[0]
    assert "Last click" in m.cases(data, 1, 3)[0]
    row = m.track(data, plan, 0, (0, 3))
    stack = np.asarray(Image.open(BytesIO(base64.b64decode(row["pixels"])))).reshape(3, 4, 64, 64)
    for j, expected in enumerate([policy, policy, outcome, outcome]):
        np.testing.assert_array_equal(stack[:, j], expected)
    assert row["kinds"] == ["Wall", "Moved", "Hit"]
    assert m.scene(data, plan, row, 2).image.size == (1280, 720)


def test_click_and_timeout_go_to_their_decision_block():
    hit = np.arange(60000) == 11999
    timeout = np.arange(60000) == 12000
    rows = [dict.fromkeys(m.METRICS, 0) for _ in range(60)]
    rows[11]["clicks"] = rows[12]["timeouts"] = 1
    chunks = m.blocks({"played": {"blocks": rows}}, dict(hit=hit, timeout=timeout))
    assert chunks[0]["clicks"] == chunks[1]["timeouts"] == 1
    assert chunks[0]["timeouts"] == chunks[1]["clicks"] == 0


def test_wall_tests_use_matching_lights_and_recorded_routes(tmp_path):
    previous = tmp_path/"previous"
    starts = np.array([[0, 1, 64]])
    lights = maze.strip.lights(32, 48001)[:, 0].reshape(1, 32, 8, 8)
    held = {a: {} for a in m.ARMS}
    for tick in m.TICKS:
        for arm in m.ARMS:
            root = (previous if tick <= 12000 else tmp_path)/arm/"eval"
            dest = root/str(1000000+tick)
            dest.mkdir(parents=True)
            np.savez(root/"probes.npz", starts=starts, lights=lights)
            inserted = np.zeros((1, 5, 1, 64, 64), np.uint8)
            lost = tick == 60000 and arm == "Student"
            inserted[0, 1, 0] = maze.frame([int(lost), 1, 64], 1, lights[0, 0])
            np.savez(dest/"predictions.npz", actions=[[3, 4]], hit=[2], after=[[[1, 1, 64]]*2], inserted=inserted)
            held[arm][str(tick)] = {k: int(not lost or k != "wall") for k, _, _ in m.FIELDS}
    probes, bank = m.held(tmp_path, previous, dict(held=held))
    assert probes["tests"] == [dict(room=0, action=1, blocked=6)]
    assert probes["results"]["Teacher"][24000]["routes"][0]["cells"] == [0, 1, 1]
    assert m.examples(probes) == {"Student lost": 0}
    page = m.dashboard([], {}, probes, bank)
    data = json.loads(page.split('id="payload" type="application/json">')[1].split("</script>")[0])
    images = np.asarray(Image.open(BytesIO(base64.b64decode(data["pixels"][0])))).reshape(-1, 64, 64)
    np.testing.assert_array_equal(images, bank[0])
    np.testing.assert_array_equal(images[0], images[-1])
    assert not np.array_equal(images[0], images[-2])
    held["Student"]["60000"]["wall"] = 1
    with pytest.raises(ValueError, match="wall scores"):
        m.held(tmp_path, previous, dict(held=held))
