"""Synthetic, short Orbit cases. Do not construct the experimental recordings."""
import numpy as np
import pytest

import orbit as O


def test_prefix_and_independent_episodes():
    frames = O.tape(619, 535)
    assert frames.shape == (535, 64, 64) and frames.dtype == np.uint8
    assert set(np.unique(frames)) == {22, 225}
    assert ((frames == 225).sum((1, 2)) == 81).all()
    np.testing.assert_array_equal(frames[:513], O.tape(619, 513))
    assert not np.array_equal(frames[:35], frames[500:])
    assert not np.array_equal(frames[:35], O.tape(620, 35))
    xy, found = O.detect(frames)
    assert found.all()
    assert np.max(abs(np.diff(xy[:500], axis=0))) <= 2
    assert np.all(np.linalg.norm(xy[:484] - xy[16:500], axis=-1) > 2)
    with pytest.raises(ValueError):
        O.tape(619, 0)


def test_short_exam_exact_detection_and_copy_fails(monkeypatch):
    monkeypatch.setattr(O.W, "COPIES", 3)
    monkeypatch.setattr(O.W, "TICKS", 385)
    monkeypatch.setattr(O.W, "STARTS", (200, 325))
    study = O.exam(613)
    assert study.centres.shape == (3, 385, 2) and study.centres.dtype.kind == "i"
    assert study.frames.shape == (3, 385, 64, 64) and study.frames.dtype == np.uint8
    assert study.T == 385 and study.seed == 613 and study.S == 64
    assert not study.body.any()
    assert not np.array_equal(study.frames[0], O.tape(613, 385))
    assert not np.array_equal(study.frames[0], study.frames[1])
    e, s = study.regular()
    for actual, expected in zip((e, s), O.W.Exam.regular(study)):
        np.testing.assert_array_equal(actual, expected)
    xy, found = O.detect(study.frames)
    assert found.all() and found.shape == (3, 385)
    np.testing.assert_array_equal(xy, study.centres)
    assert np.all(np.linalg.norm(xy[e, s] - study.centres[e, s+16], axis=-1) > O.W.HOLD)
    for i, t in zip(e, s):
        x, y = study.centres[i, t]
        assert np.all(study.frames[i, t, y-4:y+5, x-4:x+5] == 225)


def test_circle_kinematics_and_variety():
    tracks = np.stack([O._centres(42, j, 240, True) for j in range(12)])
    assert tracks.min() >= 4 and tracks.max() <= 59
    # Fit each circle from its integer positions. The angular change over
    # the observation period should agree with a single constant rate.
    rates, radii = [], []
    for path in tracks.astype(float):
        design = np.column_stack((2*path, np.ones(len(path))))
        cx, cy, bias = np.linalg.lstsq(design, (path**2).sum(1), rcond=None)[0]
        radius = np.sqrt(cx**2 + cy**2 + bias)
        delta = path - [cx, cy]
        assert np.max(abs(np.linalg.norm(delta, axis=1) - radius)) < 1
        angle = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
        t = np.arange(len(path))
        rate, phase = np.polyfit(t, angle, 1)
        assert np.max(abs(angle - (rate*t+phase))) < .07
        assert .68 < abs(rate)*radius < 1.32
        rates.append(rate)
        radii.append(radius)
    assert min(rates) < 0 < max(rates) and np.ptp(radii) > 3


def test_reject_blanks_and_multiple_paints_with_no_position_hint():
    batch = np.full((2, 4, 64, 64), 22, dtype=np.uint8)
    frames = batch.reshape(-1, 64, 64)
    frames[1] = 225
    frames[2, 30:39, 7:16] = 225
    frames[2, 1:10, 30:39] = 225
    frames[3, 30:39, 7:16] = 225
    frames[3, 30:39, 11] = 22       # split the patch
    frames[4, 20:24, 20:24] = 225   # too small
    frames[5, :9, 55:] = 124
    frames[6, 10:19, 50:59] = 123
    frames[7, 20:29, 20:29] = 225
    frames[7, 20, 20] = 22
    xy, found = O.detect(batch)
    np.testing.assert_array_equal(found, [[False]*4, [False, True, False, True]])
    assert (xy[~found] == -1).all()
    np.testing.assert_allclose(xy[found], [[59, 4], [24.05, 24.05]])
    point, ok = O.detect(frames[5])
    assert ok and point.shape == (2,)
    np.testing.assert_array_equal(point, [59, 4])
    coords, valid = O.detect(frames[:0])
    assert coords.shape == (0, 2) and valid.shape == (0,)


@pytest.mark.parametrize("invalid", [np.zeros((64, 64), float), np.zeros((1, 64, 63), np.uint8),
                                     np.zeros((64,), np.uint8), np.zeros((64, 64, 1), np.uint8)])
def test_invalid_frames(invalid):
    with pytest.raises(ValueError):
        O.detect(invalid)
