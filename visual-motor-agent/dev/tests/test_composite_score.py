"""Task 00222. Check center reading, unique identities and the zero and ceiling on open exams."""
from types import SimpleNamespace

import numpy as np
import pytest

import composite_score as S
import composite_world as W


CENTERS = [(12, 28), (30, 33), (51, 44)]


def render(centers=CENTERS, colors=W.COLORS):
    image = np.full((64, 64), W.BG, np.uint8)
    for (x, y), level in zip(centers, colors, strict=True):
        image[y-3:y+4, x-3:x+4] = level
    return image


def still(centers=CENTERS):
    # s = 24. The observed interval starts at 1, the final scored frame is 56.
    return SimpleNamespace(seed=1001, perm=0, frames=np.broadcast_to(render(centers), (1, 58, 64, 64)),
                           xy=np.broadcast_to(centers, (1, 58, 3, 2)), visible=np.ones((1, 58, 3)),
                           regular=lambda: (np.array([0]), np.array([24])))


def test_translation_boundary_and_identity():
    center = np.array(CENTERS)
    images = np.stack([render(center+[2, 0]), render(center+[2, 1]),
                       render(colors=(174, 244, 104))])[None]
    out = S.score(images, still(), 0)
    assert out["hit"].all(2).tolist() == [[True, False, False]]
    assert out["joint"].tolist() == [[True, False, False]]
    assert out["eligible"].all() and out["found"].all() and out["joint_eligible"].all()
    assert out["free_hit"][0, 2].all()
    np.testing.assert_allclose(out["dist"][0, 0], 2)
    np.testing.assert_allclose(out["dist"][0, 1], np.sqrt(5))
    assert np.all(out["area"] == 49)


def test_partial_visibility_and_crossing_endpoints():
    exam = still()
    images = np.broadcast_to(render(), (1, 3, 64, 64))
    for tick, expected in ((0, [0, 0, 0]), (1, [1, 1, 1]), (32, [1, 1, 1]),
                           (33, [0, 1, 1]), (40, [0, 1, 1]), (56, [0, 0, 1]), (57, [0, 0, 0])):
        exam.visible.fill(1)
        exam.visible[0, tick, 0] = 48/49
        assert S.score(images, exam, 0)["cross"].tolist() == [expected]
    exam.visible[0, 32] = [.5, 24/49, 25/49]
    out = S.score(images, exam, 0)
    assert out["eligible"][0, 0].tolist() == [True, False, True]
    assert not out["found"][0, 0, 1] and out["dist"][0, 0, 1] == S.MISSING
    assert not out["joint_eligible"][0, 0] and not out["joint"][0, 0]


def test_one_detection_cannot_claim_two_targets():
    # Two centers four pixels apart are each within two of the single forecast.
    centers = [(18, 24), (22, 24), (42, 42)]
    exam = still(centers)
    exam.visible[0, :, 0] = 28/49
    frame = render([(20, 24)], [104])
    out = S.score(np.broadcast_to(frame, (1, 3, 64, 64)), exam, 0)
    assert (out["hit"].sum(-1) == 1).all() and (out["free_hit"].sum(-1) == 1).all()
    assert not out["joint"].any()
    assert (out["dist"][..., 0] == 2).all()


def test_blur_halos_and_duplicate_centers():
    images = np.stack([render(), render([(20, 20)], [244])])
    smooth = np.lib.stride_tricks.sliding_window_view(
        np.pad(images, ((0, 0), (1, 1), (1, 1)), mode="edge"), (3, 3), axis=(1, 2))
    smooth = np.rint(smooth.mean(axis=(-2, -1))).astype(np.uint8)
    xy, detected, area = S.detect(smooth)
    np.testing.assert_allclose(xy[0], CENTERS)
    assert detected[0].all()
    # The medium halo around the single bright patch must earn no second detection.
    assert np.count_nonzero(area[1] >= 16) == 2
    assert detected[1].tolist() == [False, False, True]
    np.testing.assert_allclose(xy[1, 2], (20, 20))


def test_support_floor_and_excess_paint():
    images = np.full((6, 64, 64), W.BG, np.uint8)
    images[0, 20:23, 20:25] = 104
    images[1, 20:24, 20:24] = 104
    images[2, 20:29, 20:29] = 104
    images[3, 20:30, 20:30] = 104
    images[4] = 104
    images[5] = render([(10, 10), (30, 30)], [104, 104])
    xy, found, area = S.detect(images)
    assert found[:, 0].tolist() == [False, True, True, False, False, False]
    assert area[:, 0].tolist() == [15, 16, 81, 100, 4096, 98]
    np.testing.assert_allclose(xy[2, 0], (24, 24))
    assert np.all(xy[~found] == -1)


def test_validation():
    frames = np.broadcast_to(render(), (1, 3, 64, 64))
    for invalid in (frames[:, 0], frames.astype(float), frames[..., :-1]):
        with pytest.raises(ValueError):
            S.score(invalid, still(), 0)
    with pytest.raises(ValueError):
        S.score(frames, still(), 1)


@pytest.mark.parametrize("seed", W.OPEN_SEEDS)
def test_ceiling_zero_and_copy_all_appearances(seed):
    totals = []
    for perm in range(len(W.PERMS)):
        exam = W.exam(seed, perm)
        e, s = exam.regular()
        observed = exam.frames[e, s]
        future = exam.frames[e[:, None], s[:, None] + np.array([8, 16, 32])]
        eligible = np.stack([(future == W.COLORS[appearance]).sum((-1, -2)) >= 25
                             for appearance in W.PERMS[perm]], axis=-1)
        cross = [[(exam.visible[i, t-23:t+h+1] < 1).any() for h in (8, 16, 32)] for i, t in zip(e, s)]
        real = S.score(future, exam, perm)
        assert real["hit"].shape == (128, 3, 3)
        for key in ("eligible", "found", "hit", "free_hit"):
            np.testing.assert_array_equal(real[key], eligible)
        for key in ("joint", "joint_eligible"):
            np.testing.assert_array_equal(real[key], eligible.all(-1))
        np.testing.assert_array_equal(real["cross"], cross)
        assert not real["rmse"].any()
        blank = S.score(np.full_like(future, W.BG), exam, perm)
        assert all(not blank[key].any() for key in ("found", "hit", "free_hit", "joint"))
        copy = S.score(np.broadcast_to(observed[:, None], future.shape), exam, perm)
        assert not copy["joint"].any()
        np.testing.assert_array_equal(copy["eligible"], eligible)
        totals.append(copy["hit"].sum((0, 2)).tolist())
    # The same trajectories have the same copy baseline for every recoloring.
    expected = {1001: [4, 3, 1], 3001: [7, 1, 2], 3002: [2, 2, 1], 3003: [1, 2, 2]}
    assert totals == [expected[seed]]*6
