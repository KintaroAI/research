"""Frozen three-world forecasts with small CPU-only teams and genuine printed cells."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

import pages_eval as A
from world.printed_world import BLANK, render


def text_exam():
    exam = object.__new__(A.PrintedExam)
    exam.cell = 16
    codes = np.arange(80, dtype=np.uint8) % BLANK
    exam.frames = render(codes, exam.cell)[None]
    exam.episodes = np.zeros(2, int)
    exam.origins = np.array([23, 31])
    exam.truth = codes[exam.origins[:, None]+np.array(A.HORIZONS)]
    exam.baselines = dict(frequency=np.zeros_like(exam.truth), bigram=np.ones_like(exam.truth))
    return exam


def test_new_cells_reset_and_empty_same_page_groups():
    exam = text_exam()
    e, s = exam.episodes, exam.origins
    pixels = exam.frames[e[:, None], s[:, None]+np.arange(1, 33)]
    images = pixels[:, np.array(A.HORIZONS)-1]
    fields, scores = A.text_scores(exam, e, s, images, pixels)
    np.testing.assert_array_equal(fields["model"], exam.truth, strict=True)
    np.testing.assert_array_equal(fields["copy"][:, 0], [BLANK, 16])
    np.testing.assert_array_equal(fields["same_page"], [[1, 1, 1, 1, 0, 0], [0]*6])
    assert fields["clear"].all() and fields["bigram"].all() and not fields["frequency"].any()
    assert scores["16"]["same_page"]["model"]["total"] == 0
    assert scores["32"]["crossed_page"]["model"]["clear_correct"] == 2


def test_open_motion_reader_horizons_eligibility_and_radius(monkeypatch):
    e, s = np.zeros(3, int), np.array([26, 28, 70])
    images = np.broadcast_to(np.array(A.MOTION)[None, :, None, None], (3, 3, 64, 64))

    def detector(exam, copies, before, frames):
        np.testing.assert_array_equal(copies, e)
        assert np.all(before+1-s == frames[:, 0, 0, 0])
        d = np.array([[2., 1., np.nan], [0., 2., 3.], [0., 0., 0.]])
        return d[:, :, None], (d != 1.)[:, :, None], ["food", "food", "poison"]

    monkeypatch.setattr(A.E.W, "read_things", detector)
    fields, scores = A.motion_scores(None, e, s, images, "food")
    assert fields["held"].shape == (3, 2, 3)
    for i, h in enumerate(A.MOTION):
        assert scores[str(h)] == dict(held=3/5, lost=1/5, n=5, hits=3)
        np.testing.assert_array_equal(fields["eligible"][:, :, i], [[1, 1], [1, 1], [0, 1]])
        np.testing.assert_array_equal(fields["held"][:, :, i], [[1, 1], [0, 1], [0, 0]])
        np.testing.assert_array_equal(fields["lost"][:, :, i], [[0, 0], [1, 0], [0, 0]])


def labels(folder, tick):
    if tick == 180000:
        return dict(selected=[7, 1, 4], court=[4, 7, 1], discs=[0, 3, 6], text=[6, 3, 0])
    if tick in (240000, 246000):
        return dict(selected=[3, 6, 0], original=[7, 1, 4])
    return dict(selected=[7, 1, 4])


def record(folder, seed, tick, base):
    active = torch.tensor(labels(folder, tick)["selected"])
    updates = tick//500*469
    steps = torch.zeros(20, dtype=torch.long)
    steps[active] = updates
    return dict(arm="Pages", seed=seed, tick=tick, updates=updates, base_sha256=base,
                weights=torch.arange(20, dtype=torch.float32)[:, None], active=active, steps=steps)


def test_bank_and_team_checks(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "teams", labels)
    row = record(tmp_path, 2, 0, "vision")
    path = tmp_path / "0.pt"
    torch.save(row, path)
    weights, selected = A.checkpoint(tmp_path, 2, 0, "vision", 1)
    assert selected == labels(tmp_path, 0) and torch.equal(weights, row["weights"])
    for bad in (dict(steps=row["steps"]+1), dict(weights=row["weights"].double()), dict(seed=1),
                dict(base_sha256="other"), dict(active=row["active"].flip(0))):
        torch.save(dict(row, **bad), path)
        with pytest.raises(ValueError):
            A.checkpoint(tmp_path, 2, 0, "vision", 1)
    monkeypatch.setattr(A, "teams", lambda *a: dict(selected=[0, 1, 1]))
    torch.save(dict(row, active=torch.tensor([0, 1, 1])), path)
    with pytest.raises(ValueError, match="distinct"):
        A.checkpoint(tmp_path, 2, 0, "vision", 1)


class Codec:
    cfg = {}

    def __init__(self):
        self.seen = []

    def codes(self, x):
        assert not torch.is_grad_enabled()
        self.seen.append(x.numpy())
        return x[:, 3::4, 0, 0].float()[:, :, None, None, None]/255

    def paint(self, z):
        return z[:, :, 0].repeat_interleave(4, dim=1).expand(-1, -1, 64, 64)


class Offset(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))

    def ahead_block(self, history):
        assert not self.training and not self.weight.requires_grad
        return torch.ones_like(history[:, :2])*self.weight/255


@pytest.mark.parametrize("seed", [1, 2])
def test_batched_replay_team_deduplication_and_video(tmp_path, monkeypatch, seed):
    folder = tmp_path / f"Pages_s{seed}"
    folder.mkdir()
    vision = tmp_path / "vision_40000.pt"
    vision.write_bytes(b"test")
    ticks = [180000, 240000]
    for t in ticks:
        torch.save(record(folder, seed, t, A.digest(vision)), folder / f"{t}.pt")
    codec = Codec()
    text = text_exam()
    frames = np.broadcast_to(np.arange(80, dtype=np.uint8)[None, :, None, None], (1, 80, 64, 64))
    motion = SimpleNamespace(frames=frames, regular=lambda: (text.episodes, text.origins))
    calls = []
    original = A.predict

    def predict(model, team, history):
        calls.append(tuple(int(x.weight.item()) for x in team))
        return original(model, team, history)

    def detector(exam, e, before, images):
        return np.zeros((2, 2, 1)), np.ones((2, 2, 1), bool), ["ball", "food"]

    monkeypatch.setattr(A, "teams", labels)
    monkeypatch.setattr(A, "STARTS", dict.fromkeys(A.DOMAIN, 2))
    monkeypatch.setattr(A, "predict", predict)
    monkeypatch.setattr(A, "PrintedExam", lambda *args: text)
    monkeypatch.setattr(A, "motion_exam", lambda *args: motion)
    monkeypatch.setattr(A.E.W, "read_things", detector)
    monkeypatch.setattr(A.V, "load", lambda *args: codec)
    monkeypatch.setattr(A.L, "Model", lambda cfg: SimpleNamespace(predictor=Offset()))
    options = dict(vision=tmp_path, shared=tmp_path, corpus=tmp_path, seed=seed, device="cpu")
    A.evaluate(tmp_path, tick=ticks, **options)
    assert len(codec.seen) == 12
    np.testing.assert_array_equal(codec.seen[0], frames[0, text.origins[:, None]+np.arange(-23, 1)])
    np.testing.assert_array_equal(codec.seen[-1], text.observed())
    assert calls == 12*[(1, 4, 7)]+24*[(0, 3, 6)]+12*[(1, 4, 7)]
    path = folder / "forecast_180000_selected_court.npz"
    with np.load(path) as a, np.load(folder / "forecast_180000_court_court.npz") as b:
        assert a["ids"].tolist() == [7, 1, 4] and b["ids"].tolist() == [4, 7, 1]
        np.testing.assert_array_equal(a["images"], b["images"], strict=True)
        assert a["images"].shape == (4, 2, 3, 64, 64)
        expected = text.origins[:, None]+4*np.array([1, 2, 4])
        np.testing.assert_array_equal(a["images"][0, :, :, 0, 0], expected)
        assert ("movie" in a) == (seed == 1)
        if seed == 1:
            np.testing.assert_array_equal(a["movie"][:, [7, 15, 31]], a["images"][0])
            np.testing.assert_array_equal(a["observed"], codec.seen[0])
            np.testing.assert_array_equal(a["future"], frames[0, text.origins[:, None]+np.arange(1, 33)])
    summary = folder / "forecast_240000.json"
    report = json.loads(summary.read_text())
    assert report["teams"] == labels(folder, 240000)
    assert report["scores"]["original"]["text"]["1001"]["16"]["same_page"]["model"]["total"] == 0
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    (mirror / folder.name).symlink_to(folder, target_is_directory=True)
    changed = path.stat().st_mtime_ns
    A.evaluate(mirror, tick=ticks, verify=True, **options)
    assert path.stat().st_mtime_ns == changed
    summary.unlink()
    with pytest.raises(FileNotFoundError):
        A.evaluate(mirror, tick=240000, verify=True, **options)
    A.evaluate(tmp_path, tick=240000, **options)
    assert json.loads(summary.read_text()) == report


def test_reject_changed_arrays_on_replay_and_resume(tmp_path):
    path = tmp_path / "forecast.npz"
    fields = dict(images=np.zeros((2, 2), np.uint8), eligible=np.array([True]))
    A.save(path, fields, False)
    for verify in (True, False):
        with pytest.raises(AssertionError):
            A.save(path, dict(fields, eligible=np.array([False])), verify)
        with pytest.raises(ValueError, match="fields"):
            A.save(path, dict(images=fields["images"]), verify)


def test_four_checkpoints_reject_mismatched_bank(tmp_path, monkeypatch):
    labels = {"selected": [0, 1, 3]}
    monkeypatch.setattr(A, "teams", lambda *_: labels)
    data = dict(arm="Pages", seed=1, tick=0, updates=0, base_sha256="new-vision",
                weights=torch.zeros(4, 3), active=torch.tensor(labels["selected"]),
                steps=torch.zeros(4, dtype=torch.long))
    torch.save(data, tmp_path / "0.pt")
    assert A.checkpoint(tmp_path, 1, 0, "new-vision", 3, size=4)[1] == labels
    with pytest.raises(ValueError):
        A.checkpoint(tmp_path, 1, 0, "new-vision", 3)
    with pytest.raises(ValueError):
        A.checkpoint(tmp_path, 1, 0, "old-vision", 3, size=4)
