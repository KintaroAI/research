"""Task 00473. Independent tests for recording alignment, edge counts and disc shifts."""
import numpy as np
import pytest

import wandiscs_verify as audit
import wandiscs_scores as score
import wm_measures as wm
from world.watch_world import WatchWorld


def test_indices_and_anchor_match_world_from_birth():
    plan = audit.indices().reshape(4, 45)
    np.testing.assert_array_equal(plan[:, [0, -1]], [[2, 253], [258, 509], [514, 765], [770, 1021]])
    assert len(np.unique(plan)) == 180
    seed = audit.SEEDS[0]
    world = WatchWorld(16, seed=seed)
    first = np.array([0, 16, 32])
    frames, _, _ = audit.raster(*audit.trajectories(seed, first))
    for t in range(1, 209):
        state = world.step(np.zeros((16, 3)))[0]
        if t >= 176:
            np.testing.assert_array_equal(frames[:, t-176], state["image"][:3, :, :, 0], strict=True)
    with pytest.raises(ValueError, match="Unexpected recording"):
        audit.trajectories(seed, np.array([256]))


def test_threshold_repeated_endpoints_sign_and_time_alignment():
    source = np.array([[[[0, 32, 1], [31, 0, 32]]]], dtype=np.uint8)
    degree, weights = audit.edges(source)
    assert degree.tolist() == [[[[1, 2, 0], [0, 2, 1]]]]
    assert weights.tolist() == [[[[-1, 2, 0], [0, -2, 1]]]]
    row = audit.errors(source, 255-source, degree, weights)
    assert int(row["pairs"][0, 0]) == 3
    assert int(row["aligned"][0, 0]) == -96
    assert int(row["edge_sse"][0, 0]) == 3*(255**2+191**2)
    rng = np.random.default_rng(473)
    x = rng.integers(256, size=(8, 33, 6, 9), dtype=np.uint8)
    for copy, y in ((True, x[:, :-1]), (False, x[:, ::-1][:, 1:])):
        z = x[:, 1:]
        results = audit.errors(z, y, *audit.edges(z), copy=copy)
        for k, values in score.image_errors(z, y, stationary=copy).items():
            np.testing.assert_array_equal(results[k], values, strict=True)


def test_periodic_search_against_project_reader_and_ties():
    shape = np.zeros((4, 64, 64), bool)
    shape[0, 0, 0] = True
    shape[1, -1, 0] = True
    shape[2, 2:9, :2] = shape[2, 2:9, -3:] = True
    shape[3] = shape[2]
    frames = np.zeros_like(shape, dtype=np.uint8)
    frames[0, 1, 0] = frames[0, -1, 0] = 94
    frames[1, 0, -1] = 94
    frames[2] = np.roll(shape[2], (-4, 5), (0, 1))*94
    expected = np.array([[0, -1], [-1, 1], [5, -4], [0, 0]], np.int8)
    for mask in (np.ones((64, 64), bool), audit.CHECKER):
        thing = dict(shape=shape, paintable=mask, paint=94., B=np.zeros_like(frames), wrap=True, axis="xy")
        gain = (frames.astype(np.int16)-np.abs(frames.astype(np.int16)-94))*mask
        offsets, found = audit.search(gain, shape)
        shifts, values = wm.locate(frames, thing)
        np.testing.assert_array_equal(offsets, shifts)
        np.testing.assert_array_equal(found, values > 0)
        if mask.all():
            np.testing.assert_array_equal(offsets, expected, strict=True)
            assert found.tolist() == [True, True, True, False]


def test_visibility_distinguishes_boundary_far_miss_and_exact():
    offsets = np.array([[[[0, 0], [2, 0], [2, 1], [0, 0]]]], np.int8)
    found = np.array([[[True, True, True, False]]])
    totals = audit.objects(offsets, found)
    assert totals["food"]["hits"] == 2 and totals["food"]["exact"] == 1
    assert totals["poison"]["far"] == totals["poison"]["misses"] == 1
    assert totals["all_held"] == totals["all_exact"] == 0
    assert totals == score.visibility(offsets, found, np.ones_like(found))


def test_summary_keeps_s_to_s_plus_one_and_all_31_differences():
    source = np.zeros((180, 32, 2, 2), np.uint8)
    source[..., 1, 0] = 100
    restored = source.copy()
    restored[:, 23, 1, 1] = 50
    restored[:45, 31, 0, 0] = 70
    metrics = audit.errors(source, restored, *audit.edges(source))
    shifts, found = np.zeros((180, 8, 4, 2), np.int8), np.ones((180, 8, 4), bool)
    table = audit.summary(metrics, shifts, found, 192)
    assert table["all"]["transitions"] == 180*31
    assert table["tail"]["transitions"] == 180*8
    assert table["tail"]["sae"] == 45*70
    assert table["tail"]["motion_sae"] == 180*50+45*70
    assert table["tail"]["all_exact"] == 180
    assert table["latent_values"] == 82944
    case = dict(shifts=shifts, found=found, **metrics)
    assert table == score.summarize(case, found, audit.indices(), 192)
