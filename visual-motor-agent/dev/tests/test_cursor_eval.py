"""CPU tests of the cursor evaluation, including strict decision budgets and history."""
import hashlib
import json

import numpy as np
import pytest
import torch

import cursor_eval as ev
import cursor_world as world


def output(commands):
    # Always lie about the board. Only three of the four upper-left tiles agree.
    frames = np.full((len(commands), 8, 64, 64), 255, np.uint8)
    for i, ch in enumerate(commands):
        if ch == "?":
            frames[i, :2, :16, :16] = world.TILES["U"]
            frames[i, 2:4, :16, :16] = world.TILES["D"]
        else:
            frames[i, :3, :16, :16] = world.TILES[ch]
            frames[i, 3, :16, :16] = 22
    return frames


def script(paths):
    steps = iter(range(24))

    def predict(inputs):
        j = next(steps)
        choices = [p[j] for p in paths if len(p) > j]
        assert len(inputs) == len(choices)
        return output(choices)

    return predict


def test_deadlines_shortest_and_padding():
    starts = np.array([[0, 1, 2], [0, 7, 1], [3, 4, 5], [0, 6, 0], [0, 0, -1]], np.int16)
    paths = ["?"*10+"RC"+"C"*10+"RC", "DRCUC", "U"*11+"R", "DC"+"?"*12, "C"]
    data = ev.rollout(starts, script(paths), examples=(1, 3, 0))
    assert data["hit"].tolist() == [[12, 24], [3, 5], [0, 0], [2, 0], [1, 0]]
    for i, p in enumerate(paths):
        n = len(p)
        assert data["actions"][i, :n].tobytes() == p.encode()
        assert not (data["actions"][i, n:] != b"").any()
        assert not data["glyphs"][i, n:].any()
        assert (data["boards"][i, :n+1] >= 0).all()
        assert (data["boards"][i, n+1:] == -1).all()
    assert data["boards"][2, 12].tolist() == [4, 4]  # Landed without a click.
    assert data["boards"][0, 12].tolist() == [1, 2]  # Clicked exactly on the deadline.
    for i, row in enumerate(data["examples"]):
        n = len(paths[row])
        assert np.array_equal(data["forecasts"][i, :n], output(paths[row]))
        assert not data["forecasts"][i, n:].any()
    result = ev.group(*(data[k][:4] for k in ("starts", "boards", "actions", "hit")))
    # D then R is optimal on row 1 although the teacher would move R first.
    assert result == dict(n=4, readable=3, teacher=1, closer=2, reached=4, hit=3, shortest=2,
                          excess=10, second=2, second_shortest=1, second_excess=10,
                          moves=55, unreadable=22)


def test_real_observations_only_and_continuous_second_target():
    transitions = iter([(0, 1, "R", 1, 1), (1, 1, "C", 1, 7), (1, 7, "?", 1, 7),
                        (1, 7, "D", 7, 7), (7, 7, "C", 7, 7)])
    history = [world.draw(0, 1)]*24
    digest = hashlib.sha256()

    def predict(inputs):
        assert inputs.dtype == np.uint8
        np.testing.assert_array_equal(inputs, np.array([history[-24:]]))
        digest.update(inputs)
        a, b, ch, x, y = next(transitions)
        history.extend([world.draw(a, b, ch)]*4 + [world.draw(x, y)]*4)
        return output(ch)

    data = ev.rollout(np.array([[0, 1, 7]], np.int16), predict, examples=(0,))
    assert data["history_sha256"].item() == digest.hexdigest()
    assert data["hit"].tolist() == [[2, 5]]
    assert data["boards"][0, :6].tolist() == [[0, 1], [1, 1], [1, 7], [1, 7], [7, 7], [7, 7]]


def test_matched_starts_and_perfect_reference(monkeypatch):
    starts = ev.trials()
    assert starts.shape == (396, 3)
    assert np.array_equal(starts[360:, 0], np.arange(36))
    assert (starts[360:, 2] == -1).all()
    paths = []
    for x, y, z in starts:
        actions = ""
        for goal in (y, z):
            if goal == -1:
                break
            while x != goal:
                actions += world.teacher(x, goal)
                x = world.move(x, actions[-1])
            actions += "C"
        paths.append(actions)
    with monkeypatch.context() as m:
        m.setattr(world, "teacher", lambda *_: pytest.fail("Teacher called during play"))
        data = ev.rollout(starts, script(paths))
    assert data["examples"].tolist() == [0, 1, 180, 181]
    scores = ev.scores(data)
    assert scores["click"] == dict(n=36, hit=36, unreadable=0)
    for key, rows in (("held", paths[:180]), ("seen", paths[180:360])):
        assert scores[key] == dict(n=180, readable=180, teacher=180, closer=180, reached=180,
                                   hit=180, shortest=180, excess=0, second=180,
                                   second_shortest=180, second_excess=0,
                                   moves=sum(map(len, rows)), unreadable=0)


def test_predicted_codes_reference_the_last_real_clip():
    sizes = []

    class Codec:
        def codes(self, frames):
            assert torch.is_inference_mode_enabled()
            sizes.append(len(frames))
            return frames[:, ::4, None, :1, :1].float()/255

        def paint(self, z):
            return z.squeeze(2).expand(-1, -1, 64, 64).repeat_interleave(4, dim=1)

    class Predictor:
        def ahead_block(self, z):
            assert z.shape[1] == 6
            return torch.tensor([0.6, 13.4]).view(1, 2, 1, 1, 1)/255

    frames = np.zeros((65, 24, 64, 64), np.uint8)
    frames[:, 20:] = np.arange(65, dtype=np.uint8)[:, None, None, None]+191
    result = ev.predict(Codec(), Predictor(), frames, "cpu")
    assert sizes == [64, 1] and result.dtype == np.uint8 and result.shape == (65, 8, 64, 64)
    assert (result[:, :4] == np.minimum(255, np.arange(65)+192)[:, None, None, None]).all()
    assert (result[:, 4:] == np.minimum(255, np.arange(65)+204)[:, None, None, None]).all()


def test_checkpoint_identity(tmp_path):
    weights = np.zeros(2699200, dtype=np.float32)
    (tmp_path/"weights").mkdir()
    path = tmp_path/"weights"/"32.npy"
    np.save(path, weights)
    state = tmp_path/"state_32.json"
    state.write_text(json.dumps(dict(sha256=hashlib.sha256(weights).hexdigest(), tick=32, steps=32)))
    assert np.array_equal(ev.vector(tmp_path, 32), weights)
    weights[-1] = 1
    np.save(path, weights)
    with pytest.raises(ValueError, match="checkpoint"):
        ev.vector(tmp_path, 32)


def test_follow_waits_only_for_marker(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError):
        ev.vector(tmp_path, 100)
    times = iter([5, 1204, 1205])
    sleeps = []
    monkeypatch.setattr(ev.time, "monotonic", lambda: next(times))
    monkeypatch.setattr(ev.time, "sleep", sleeps.append)
    with pytest.raises(TimeoutError, match="state_100.json"):
        ev.vector(tmp_path, 100, follow=True)
    assert sleeps == [1]
