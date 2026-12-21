"""Time-based dispatch for four-block forecasts and continuous videos."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import clock_eval as A


def test_all_recolorings_follow_one_clock_across_copy_boundaries():
    copies = np.repeat(np.arange(16), 8)
    starts = np.tile(np.arange(63, 449, 55), 16)
    exams = [SimpleNamespace(seed=r, perm=p, regular=lambda: (copies, starts))
             for r in A.W.OPEN_SEEDS for p in range(6)]
    seen = set()
    for seed in (1, 2):
        for draw in range(4):
            data = A.schedule(seed, draw, exams)
            ids, gains = data["ids"], data["gains"]
            assert ids.shape == gains.shape == (4, 6, 128, 4, 2)
            assert ids.dtype == np.uint8 and gains.dtype == np.float32 and (gains == .5).all()
            for j, recording in enumerate(A.W.OPEN_SEEDS):
                table = A.M.pairs(500, seed, recording, draw)
                for i in range(4):
                    expected = table[(copies*500 + starts + 8*i)//16]
                    np.testing.assert_array_equal(ids[j, :, :, i], np.broadcast_to(expected, (6, 128, 2)))
            seen.add(ids.tobytes())
    assert len(seen) == 8
    exams[4].regular = lambda: (copies, starts+1)
    with pytest.raises(ValueError, match="identical origins"):
        A.schedule(1, 0, exams)


def test_reject_unregistered_times_and_invalid_pairs(monkeypatch):
    for recording, tick in ((2001, 23), (1001, -1), (1001, 8000)):
        with pytest.raises(ValueError):
            A.clock(1, recording, 0, np.array([tick]))
    for pair in ([1, 1], [1, 20], [3, 0]):
        monkeypatch.setattr(A.M, "pairs", lambda n, *args: np.tile(np.uint8(pair), (n, 1)))
        with pytest.raises(ValueError, match="sorted pairs"):
            A.clock(1, 1001, 0, np.array([23]))


class Codec:
    def codes(self, pixels):
        return pixels[:, 3::4, 0, 0].float()[:, :, None, None, None] / 255

    def paint(self, codes):
        return codes[:, :, 0].repeat_interleave(4, dim=1).expand(-1, -1, 64, 64)


class Delta:
    def __init__(self, number):
        self.number = number
        self.calls = []

    def ahead_block(self, history):
        self.calls.append(history.clone())
        # After averaging, a pair adds the sum of its IDs in grayscale levels.
        return torch.full_like(history[:, :2], 2*self.number/255.)


def forbidden(_):
    raise AssertionError("The clock must never ask a gate to inspect observations")


def test_continuous_dispatch_uses_last_observation_and_only_selected_predictors():
    frames = np.zeros((500, 64, 64), np.uint8)
    frames[:, 0, 0] = np.arange(500) % 250
    expected = A.M.pairs(32, 1, 1001, 0)[np.arange(23, 500)//16]
    for pixels in (frames, 255-frames):
        models = [Delta(i) for i in range(20)]
        data = A.continuous(Codec(), models, forbidden, pixels, "cpu")
        assert (data["ids"][:23] == -1).all() and (data["gains"][:23] == 0).all()
        assert (data["gains"][23:] == .5).all()
        np.testing.assert_array_equal(data["ids"][23:], expected)
        for m in models:
            rows = np.flatnonzero((expected == m.number).any(1))
            assert len(m.calls) == int(bool(len(rows)))
            if len(rows):
                actual = m.calls[0][:, -1, 0, 0, 0]
                np.testing.assert_allclose(actual, pixels[rows+23, 0, 0]/255.)


@pytest.mark.parametrize("seed", [1, 2])
def test_shared_archives_and_independent_draws_at_both_budgets(monkeypatch, tmp_path, seed):
    assert A.ENDS[60000] == (20000, *range(35000, 60001, 5000))
    assert A.ENDS[480000] == (120000, 240000, 360000, *range(455000, 480001, 5000))
    monkeypatch.setattr(A, "ENDS", {60000: (20000, 60000), 480000: (120000, 480000)})
    monkeypatch.setattr(A.T, "STARTS", 2)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda x: x)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "cpu fixture")
    monkeypatch.setattr(A.E, "observed", lambda exam: exam.frames)
    monkeypatch.setattr(A.E.S, "score", lambda x, *args: dict(hit=x[:, :, 0, 0]))

    def exam(r, p):
        frames = np.full((2, 24, 64, 64), p, np.uint8)
        return SimpleNamespace(seed=r, perm=p, frames=frames,
                               regular=lambda: (np.array([0, 1]), np.array([63, 118])))

    monkeypatch.setattr(A.W, "exam", exam)
    ref = tmp_path / f"Dense_s{seed}"
    ref.mkdir()
    inputs = [A.E.T.C.T.digest(exam(r, p).frames) for r in A.W.OPEN_SEEDS for p in range(6)]
    (ref / "exam.json").write_text(json.dumps(dict(inputs=inputs)))
    folder = tmp_path / f"Clock_s{seed}"
    folder.mkdir()
    loaded = []

    def load(path, previous, model_seed, tick, device):
        assert path == folder and model_seed == seed
        loaded.append(tick)
        return Codec(), [Delta(i) for i in range(20)], forbidden

    monkeypatch.setattr(A.M, "load", load)
    streams = {k: np.full((500, 64, 64), i, np.uint8) for i, k in enumerate(("switch", "shades"))}
    monkeypatch.setattr(A.V, "streams", lambda _: streams)
    trace = A.continuous
    monkeypatch.setattr(A, "continuous", lambda *args: trace(*args[:-1], "cpu"))
    shared = [folder / f"schedule_{d}.npz" for d in range(4)]
    if seed == 1:
        shared.extend(tmp_path / f"{k}.npz" for k in streams)
    for end, ticks in A.ENDS.items():
        loaded.clear()
        for verify in (False, True):
            A.evaluate(tmp_path, tmp_path, seed, None, end, verify)
        assert loaded == list(ticks)*2
        assert json.loads((folder / f"verify_{end}.json").read_text())["ticks"] == list(ticks)
        with pytest.raises(FileExistsError):
            A.evaluate(tmp_path, tmp_path, seed, None, end)
        if end == 60000:
            modified = [path.stat().st_mtime_ns for path in shared]
        else:
            assert modified == [path.stat().st_mtime_ns for path in shared]
        assert (folder / f"movie_{end}.npy").exists() == (seed == 1)
        assert len(list(tmp_path.glob("*.npz"))) == (2 if seed == 1 else 0)
        for d in range(4):
            with np.load(shared[d]) as routes:
                changes = routes["ids"].sum(-1).cumsum(-1)[..., [0, 1, 3]]
            expected = changes + np.arange(6)[None, :, None, None]
            for tick in ticks:
                with np.load(folder / f"forecast_{tick}_{d}.npz") as f:
                    np.testing.assert_array_equal(f["hit"], expected)
                    if seed == 1 and tick == end and d == 0:
                        movie = np.load(folder / f"movie_{end}.npy")
                        np.testing.assert_array_equal(movie[:, [7, 15, 31]], f["images"][0, 3])
