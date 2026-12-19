"""Reconstruction is a separate true-clip pass after the independent forecast."""
import numpy as np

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
