"""Pixel-only tape, motion and ground truth checks for the three-square world."""
import hashlib

import numpy as np
import pytest

import composite_world as W


def test_motion_and_reflection():
    p = np.array([-55., -54., 2.75, 3., 3.25, 59.75, 60., 60.25, 117., 118.])
    np.testing.assert_allclose(W._reflect(p), [59, 60, 3.25, 3, 3.25, 59.75, 60, 59.75, 3, 4])
    rng = np.random.default_rng(825)
    t = np.arange(500)
    bounce, orbit, curve = (f(rng, t) for f in (W._bounce, W._orbit, W._curve))
    for path in (bounce, orbit, curve):
        assert path.shape == (500, 2) and path.min() >= 3 and path.max() <= 60
        speed = np.linalg.norm(np.diff(path, axis=0), axis=1)
        assert speed.max() <= 1.1
        # Exclude steps that reflect off a wall.
        inside = np.all((path[:-1] > 4.1) & (path[:-1] < 58.9), axis=1)
        assert speed[inside].min() >= .599
        if path is bounce or path is orbit:
            assert np.ptp(speed[inside]) < 1e-10
        else:
            assert np.ptp(speed[inside]) > .3
    delta = np.diff(bounce, axis=0)
    assert (delta.min(0) < 0).all() and (delta.max(0) > 0).all()
    # An actual circle with constant angular velocity.
    design = np.column_stack((2*orbit, np.ones(len(orbit))))
    centre = np.linalg.lstsq(design, (orbit**2).sum(axis=1), rcond=None)[0][:2]
    relative = orbit - centre
    radius = np.linalg.norm(relative, axis=1)
    assert np.ptp(radius) < 1e-10 and 12 <= radius[0] <= 22
    angle = np.unwrap(np.arctan2(relative[:, 1], relative[:, 0]))
    assert np.ptp(np.diff(angle)) < 1e-10


def test_paint_occlusion_and_depth():
    xy = np.array([[[x, 12], [20, 12], [60, 3]] for x in (13, 15, 20, 25, 27)])
    frames = W._paint(xy, (0, 2, 1), 1)
    assert (frames[:, 0:7, 57:64] == 104).all()
    assert (frames[:, 9:16, 17:24] == 244).all()
    np.testing.assert_array_equal((frames == 174).sum((1, 2)), [49, 35, 0, 35, 49])
    assert W._paint(xy, (1, 2, 0), 1)[2, 12, 20] == 174
    assert frames[0, 16, 13] == frames[0, 13, 9] == 20


def test_pairing_visibility_and_origins():
    assert W.PERMS == ((0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 2, 1), (2, 1, 0), (1, 0, 2))
    ref = W.exam(1001, 0)
    assert ref.frames.shape == (16, 500, 64, 64) and ref.frames.dtype == np.uint8
    assert ref.xy.shape == (16, 500, 3, 2) and ref.xy.dtype.kind == "i"
    assert ref.visible.shape == (16, 500, 3) and ref.visible.dtype.kind == "f"
    assert ref.xy.min() >= 3 and ref.xy.max() <= 60
    assert (np.sort(ref.depth, axis=-1) == [0, 1, 2]).all()
    assert len(np.unique(ref.depth, axis=0)) > 1
    assert len(np.unique(ref.xy, axis=0)) == 16
    e, s = ref.regular()
    np.testing.assert_array_equal(e, np.repeat(np.arange(16), 8))
    np.testing.assert_array_equal(s, np.tile(np.arange(63, 449, 55), 16))
    assert s.min() == 63 and s.max() == 448 and s.max()+32 < ref.T
    for law, color in enumerate((104, 174, 244)):
        count = (ref.frames == color).sum((2, 3))
        np.testing.assert_array_equal(ref.visible[:, :, law], count/49)
    assert (ref.visible[np.arange(16), :, ref.depth[:, -1]] == 1).all()
    overlap = np.zeros((16, 500), dtype=bool)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        overlap |= (abs(ref.xy[:, :, i] - ref.xy[:, :, j]) < 7).all(axis=-1)
    np.testing.assert_array_equal(overlap, (ref.visible < 1).any(-1))
    window = overlap[e[:, None], s[:, None]+np.arange(1, 33)]
    assert window.any(axis=1).any() and (~window.any(axis=1)).any()
    for perm, appearances in enumerate(W.PERMS):
        other = W.exam(1001, perm)
        for key in ("xy", "depth", "visible"):
            np.testing.assert_array_equal(getattr(ref, key), getattr(other, key))
        remap = np.arange(256, dtype=np.uint8)
        remap[list(W.COLORS)] = [W.COLORS[a] for a in appearances]
        for i in range(ref.E):
            np.testing.assert_array_equal(other.frames[i], remap[ref.frames[i]])


def test_training_schedule_and_tape():
    assert [W.training_perm(i) for i in range(120)] == [0]*40 + [1, 2]*40
    tape = W.train(1)
    assert tape.shape == (60000, 64, 64) and tape.dtype == np.uint8
    for i, perm in ((0, 0), (39, 0), (40, 1), (41, 2), (118, 1), (119, 2)):
        xy, depth = W._episode(1, i, False)
        np.testing.assert_array_equal(tape[500*i:500*(i+1)], W._paint(xy, depth, perm))
    digest = hashlib.sha256(tape).digest()
    del tape
    assert hashlib.sha256(W.train(1)).digest() == digest


def test_recording_separation():
    # Check that each episode has a distinct path for each object in both splits.
    seen = [set() for _ in W.LAWS]
    for testing, seeds, n in ((True, (1001, 3001, 3002, 3003), 16), (False, (1, 2), 120)):
        for seed in seeds:
            for i in range(n):
                xy, _ = W._episode(seed, i, testing)
                for law, paths in enumerate(seen):
                    path = xy[:, law].tobytes()
                    assert path not in paths
                    paths.add(path)
    for seed in (1, 2, 999):
        with pytest.raises(ValueError):
            W.exam(seed, 0)
    for seed in (3, 1001, 3001, 3002, 3003):
        with pytest.raises(ValueError):
            W.train(seed)
    for perm in (-1, 6):
        with pytest.raises(ValueError):
            W.exam(1001, perm)
