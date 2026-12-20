"""Synthetic paired forecasts, rank changes, expert counts and Dense reproduction."""
import json

import numpy as np
import pytest

import correction_tables as C


def test_individual_and_joint_reversals_have_distinct_denominators():
    valid = np.ones((1, 5, 3, 3), bool)
    valid[:, 4, :, 2] = False
    cross = np.zeros((1, 5, 3), bool)
    near = np.zeros_like(cross)
    cross[:, 0], near[:, 1] = True, True
    masks = C.S.Masks(valid, cross, near)
    ref = np.zeros((1, 1, 5, 3, 3), bool)
    trial = np.zeros_like(ref)
    ref[:, :, [0, 2]] = True
    trial[:, :, [1, 2]] = True
    ref[:, :, 4, :, :2] = True  # Two lost hits but no additional eligible joint case.
    row = C.score(trial, masks, ref)
    assert row["lost"] == [5/14]*3 and row["gained"] == [3/14]*3
    assert row["delta"] == [2/14]*3
    assert row["joint"] == [.5]*3 and row["joint_delta"] == [0]*3
    assert row["cross16"] == 0 and row["near16"] == 1
    for label in ("lost", "gained", "both", "neither"):
        assert row["joint_"+label] == [.25]*3
    trial[:, :, 1] = False
    assert C.score(trial, masks, ref)["joint_delta"] == [.25]*3
    assert C.score(ref, masks, trial)["joint_delta"] == [-.25]*3


def test_priority_stream_and_direction():
    source = C.sources()
    assert source.shape == (4, 4, 3, 128, 4, 16)
    assert (source != np.arange(16)).all()
    assert (np.sort(source, axis=-1) == np.arange(16)).all()
    # Generate full 12-grid streams even though the correction uses four.
    rng = np.random.default_rng([225, 3002, 4, 3])
    for origin in range(3):
        priorities = rng.random((12, 16))
        for block in range(4):
            order = sorted(range(16), key=priorities[block].__getitem__)
            actual = source[3, 2, 1, origin, block]
            for i, j in zip(order, order[1:]+order[:1]):
                assert actual[i] == j


def test_rank_reversals_and_first_expert_changes():
    # Constant pairs, reversed ranks, changed second experts and disjoint pairs.
    ids = np.zeros((1, 1, 1, 4, 16, 2), np.uint8)
    ids[:] = [18, 19]
    ids[..., 1, ::2, :] = [19, 18]
    ids[..., 2, ::2, :] = [18, 4]
    ids[..., 3, ::2, :] = [4, 3]
    source = np.broadcast_to(np.roll(np.arange(16), -1), ids.shape[:-1]).copy()
    row = C.changes(ids, source)
    assert row == dict(ordered=.75, unordered=.5, top=.5,
                       by_block_ordered=[0, 1, 1, 1], by_block_unordered=[0, 0, 1, 1])
    source[..., 1, 0] = 0
    with pytest.raises(ValueError, match="workload"):
        C.changes(ids, source)


def test_unweighted_selection_counts_and_ranked_gains():
    ids = np.empty((1, 1, 1, 4, 16, 2), np.uint8)
    ids[:] = [0, 1]
    ids[..., 2:, :, :] = [2, 3]
    gains = np.full(ids.shape, .5, np.float32)
    gains[..., ::2, :] = [.75, .25]
    row = C.routing(ids, gains)
    assert row["counts"] == [32]*4+[0]*16
    assert row["effective"] == pytest.approx(4)
    assert row["by_block_effective"] == pytest.approx([2]*4)
    assert row["peak"] == .25 and row["top_gain"] == .625
    for bad in ([.5, .4], [.4, .6], [1.1, -.1], [np.nan, np.nan]):
        with pytest.raises(ValueError, match="weights"):
            C.routing(ids, np.full_like(gains, bad))
    for bad in ([20, 2], [2, 2]):
        with pytest.raises(ValueError, match="expert"):
            C.routing(np.full_like(ids, bad), gains)


def record(hit):
    valid = np.ones_like(hit)
    return dict(hit=hit, eligible=valid, joint=hit.all(-1), joint_eligible=valid.all(-1),
                images=np.zeros((*hit.shape[:-1], 2, 2), np.uint8))


def test_all_saves_draws_and_fixed_dense_reference(tmp_path, monkeypatch):
    valid = np.ones((4, 128, 3, 3), bool)
    monkeypatch.setattr(C.S, "masks", lambda: C.S.Masks(valid, valid[:, :, 1], valid[:, :, 1]))
    ids = np.zeros((*C.GRID, 2), np.uint8)
    ids[..., 1] = np.arange(1, 17)
    gains = np.full(ids.shape, .5, np.float32)
    source = C.sources()
    np.savez_compressed(tmp_path / "routes.npz", ids=ids, gains=gains, source=source)
    old = np.ones((4, 6, 128, 3, 3), bool)
    old[:, 3:, :64, 1] = False
    normal = np.ones((4, 3, 128, 3, 3), bool)
    normal[:, :, :, 2] = False
    shuffle = normal.copy()
    shuffle[:, :, :, 1] = False
    for key, hit in (("base", old), ("removed", old[:, 3:]), ("normal", normal), ("trial", shuffle)):
        np.savez_compressed(tmp_path / f"{key}.npz", **record(hit))
    out, previous = tmp_path / "out", tmp_path / "previous"
    for seed in (1, 2):
        folder, dense = out / f"Correct_s{seed}", previous / f"Dense_s{seed}"
        folder.mkdir(parents=True)
        dense.mkdir(parents=True)
        (dense / "forecast_60000.npz").symlink_to(tmp_path / "base.npz")
        for tick in C.SAVES:
            for key in ("routes", "normal", "removed"):
                (folder / f"{key}_{tick}.npz").symlink_to(tmp_path / f"{key}.npz")
            for d in C.DRAWS:
                key = "trial" if (tick, d) == (35000, 0) else "normal"
                (folder / f"shuffle_{tick}_{d}.npz").symlink_to(tmp_path / f"{key}.npz")
    C.tables(out, previous)
    summary = json.loads((out / "summary.json").read_text())
    assert set(summary["runs"]) == {"Correct_s1", "Correct_s2"}
    for run in summary["runs"].values():
        means = run["mean"]
        assert means["normal"]["accuracy"] == [1, 1, 0]
        assert means["removed"]["delta"] == [0, .5, -1]
        assert means["removed"]["joint_delta"] == [0, .5, -1]
        assert means["shuffled"]["delta"] == [0, 1/24, 0]
        assert means["shuffled"]["changed"]["ordered"] == 1
        assert means["shuffled"]["changed"]["top"] == 0
        assert run["by_draw"]["0"]["lost"] == [0, 1/6, 0]
        assert run["by_save"]["35000"]["shuffled"]["joint_lost"] == [0, .25, 0]
        assert run["draws_by_save"]["35000"]["0"]["accuracy"] == [1, 0, 0]
    # A changed intervention schedule and an early removal differing only
    # in image bytes must both be rejected.
    source[0, 0, 0, 0, 0] = np.arange(16)
    with pytest.raises(ValueError, match="cycles"):
        C.routes(tmp_path / "routes.npz", source)
    mismatch = record(old[:, 3:])
    mismatch["images"][0, 0, 0] = 1
    early = folder / "removed_35000.npz"
    early.unlink()
    np.savez_compressed(early, **mismatch)
    with pytest.raises(AssertionError, match="Dense mismatch"):
        C.summarize(folder, dense, C.S.masks(), C.sources())
