"""Reconstruction is a separate true-clip pass after the independent forecast."""
from types import SimpleNamespace

import numpy as np
import pytest

import fixed_mask_reconstruction as R


class Identity:
    clip = 4

    def __init__(self):
        self.seen = []

    def codes(self, x):
        self.seen.append(x.numpy())
        return x.float()/255

    def paint(self, x):
        return x


def test_clip_and_history_offsets():
    model = Identity()
    # Exercise reordered copies, duplicate histories and a short final batch.
    frames = np.arange(200, dtype=np.uint8).reshape(2, 100, 1, 1)
    e = np.arange(69) % 2
    s = np.arange(69) % 9 + 42
    frame, unique = R.reconstruct(model, frames, e, s)
    np.testing.assert_array_equal(frame, frames[e, s+16])
    np.testing.assert_array_equal(np.concatenate(model.seen[::2]), frames[e[:, None], s[:, None]+np.arange(-23, 1)])
    np.testing.assert_array_equal(np.concatenate(model.seen[1::2]), frames[e[:, None], s[:, None]+np.arange(13, 17)])
    assert unique == dict(histories=18, codes=18)


def test_reconstruction_detector(monkeypatch):
    def read(exam, e, start, frames):
        np.testing.assert_array_equal(start, [31, 32, 33, 34])
        assert frames.shape == (4, 1, 1, 1)
        return (np.array([2., 0., 3., np.nan]).reshape(1, 4, 1),
                np.array([True, False, True, False]).reshape(1, 4, 1), ["ball"])

    monkeypatch.setattr(R.E.W, "read_things", read)
    score = R.measure(None, np.zeros(4), np.arange(16, 20), np.zeros((4, 1, 1)), "ball")
    assert score == dict(held=1/3, lost=1/3, n=3, pictures=1)


@pytest.mark.parametrize("world,kind", [("court", "ball"), ("discs", "food")])
def test_routed_replay_and_reconstruction_share_evaluated_world(tmp_path, monkeypatch, world, kind):
    frames = np.arange(320).astype(np.uint8).reshape(1, -1, 1, 1)
    copies, starts = np.zeros(256, int), np.arange(256)+24
    exam = SimpleNamespace(seed=1001, frames=frames, regular=lambda: (copies, starts))
    marks = {world: {key: "hash" for key in R.E.EXAMS}}
    archived = {"n": [256]*3, kind: [0.]*3, "lost": [1.]*3}
    closed = []

    def adapter(root, arm, seed, step, domain):
        assert (root, arm, seed, domain) == (tmp_path, "Routed", 2, world)
        model = Identity()
        return SimpleNamespace(model=model, close=lambda: closed.append((step, len(model.seen))))

    def replay(reader, exam, e, s, path, meta):
        assert meta["route"] == world and not reader.model.seen
        return np.zeros((256, 32, 1, 1), np.uint8)

    def read(exam, e, s, predicted):
        actual = exam.frames[e, s+1]
        return np.zeros((1, 256, 1)), np.full((1, 256, 1), np.array_equal(predicted[:, 0], actual)), [kind]

    monkeypatch.setattr(R.A, "adapter", adapter)
    monkeypatch.setattr(R.A, "read_record", lambda *args: archived)
    monkeypatch.setattr(R.E, "fingerprint", lambda _: "hash")
    monkeypatch.setattr(R.E.W, "read_things", read)
    monkeypatch.setattr(R, "replay", replay)
    for last in ("discs", "court"):
        row = R.inspect(tmp_path, "Routed", 2, last, world, exam, marks)
        assert row["target"] == kind and row["forecast"]["held"] == 0
        assert row["reconstruction"]["held"] == 1
    assert closed == [(238000, 8), (240000, 8)]
