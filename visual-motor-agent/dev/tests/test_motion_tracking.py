"""Synthetic endpoint, control and aggregation checks. No training or exam files."""
import json

import numpy as np
import pytest

import motion_tracking as M


def test_centers_use_last_pixel_of_tile_and_reject_shared_centers():
    xy = np.array([[[15, 15], [16, 15], [60, 48]],
                   [[16, 16], [31, 31], [32, 48]]])
    tile, clear = M.centers(xy, np.array([[1., .99, 1.], [1., 0., 1.]]))
    np.testing.assert_array_equal(tile, [[0, 1, 15], [5, 5, 14]])
    np.testing.assert_array_equal(clear, [[True, False, True], [False, False, True]])


def test_endpoint_masks_and_controls():
    tile = np.zeros((1, 4, 6, 3), dtype=int) + [0, 2, 3]
    tile[:, :, 5, 0] = 1
    clear = np.ones_like(tile, dtype=bool)
    clear[0, 0, 4, 1] = False  # Earlier control absent. Keep raw retention.
    clear[0, 1, 5, 1] = False  # Later control absent. Only its earlier pair matters.
    clear[0, 2, 4, 0] = False  # Earlier target absent. Exclude from last4 only.
    clear[0, 3, 5, 0] = False  # Later target absent. Also exclude from last8.
    eligible = np.ones((1, 4, 3), dtype=bool)
    eligible[0, 1, 0] = False
    masks = M.subsets(M.Index(tile, clear, None, eligible))
    latest = masks["last4"]["cross"]
    np.testing.assert_array_equal(latest["target"][0, :, 0, 0], [1, 1, 0, 0])
    np.testing.assert_array_equal(latest["paired"][0, :, 0, 0], [0, 1, 0, 0])
    np.testing.assert_array_equal(latest["forecast"][0, :, 0, 0], [1, 0, 0, 0])
    assert not latest["target"][..., 1:].any()
    np.testing.assert_array_equal(masks["last8"]["cross"]["target"][0, :, 0, 0], [1, 1, 1, 0])
    for cond in ("cross", "stay"):
        for key in ("target", "paired"):
            steps = np.concatenate([masks[f"g{i}{i+1}"][cond][key] for i in range(5)], axis=2)
            np.testing.assert_array_equal(masks["pooled4"][cond][key], steps)
            np.testing.assert_array_equal(masks["pooled8"][cond][key].shape, (1, 4, 4, 3))


def test_pair_encoding_is_unordered_and_lossless():
    tile = np.array([[[[0, 1, 2], [9, 5, 6]]]])
    paths = np.zeros((1, 3, 1, 2, 16, 2), np.uint8) + np.array([1, 2], np.uint8)
    paths[..., 0, 0, :] = [18, 19]
    paths[..., 1, 9, :] = [19, 18]
    paths[..., 1, 5, :] = [1, 3]
    pairs = M.selections(paths, tile)
    assert (pairs[..., 0] == 379).all()
    assert (pairs[..., 0, 1] != pairs[..., 1, 1]).all()
    for bad in ([2, 2], [9, 20]):
        paths[..., 0, 0, :] = bad
        with pytest.raises(ValueError):
            M.selections(paths, tile)


def test_matched_retention_and_two_other_controls():
    prev = np.array([[[[[10, 20, 20], [10, 20, 30]]]]])
    now = np.array([[[[[20, 20, 10], [10, 20, 30]]]]])
    target = np.ones((1, 1, 2, 3), bool)
    paired = target.copy()
    paired[:, :, 1] = False
    # In the first transition, one pair stays. The three objects match two,
    # one and one of their respective controls. The second is raw only.
    result = M.retention(prev, now, dict(target=target, paired=paired))
    assert result == pytest.approx(dict(target_only=4/6, retained=1/3, control=4/6, adjusted=-1/3))
    constant = np.full_like(prev, 55)
    assert M.retention(constant, constant, dict(target=target, paired=paired))["adjusted"] == 0


def test_pooled_rate_uses_equal_recordings():
    mask = np.ones((2, 1, 2, 3), bool)
    mask[0, 0, 0, 1:] = False
    mask[1, 0, 0] = False
    scores = np.zeros((2, 3, 1, 2, 3))
    scores[0, :, :, 0, 0] = 1
    scores[1, 0] = 1
    assert M.rate(scores, mask) == pytest.approx((1/4 + 1/3) / 2)
    mask[1] = False
    with pytest.raises(ValueError):
        M.rate(scores, mask)


def test_archives_and_report(tmp_path, monkeypatch):
    # First law moves each grid, second stays, third moves every two grids.
    tile = np.zeros((4, 128, 6, 3), int)
    tile[..., 0] = np.arange(6)
    tile[..., 1] = 6
    tile[..., 2] = 7 + np.arange(6)//2
    truth = np.full((4, 128, 3, 2), 32)
    idx = M.Index(tile, np.ones_like(tile, bool), truth, np.ones(truth.shape[:-1], bool))
    monkeypatch.setattr(M, "index", lambda: idx)
    shape = (4, 6, 128, 3, 3)
    xy = np.full((*shape, 2), -1.)
    xy[:, 3, :, 1, :, :] = [34, 32]  # Exactly two pixels in only one unseen assignment.
    xy[:, 4, :, 1, :, :] = [34, 33]
    hit = np.zeros(shape, dtype=bool)
    hit[:, 3, :, 1] = True
    paths = np.zeros((4, 6, 128, 8, 16, 2), np.uint8)
    # Invalid pairs in training assignments and blank future grids must stay unused.
    paths[:, 3:, :, :6, :, 1] = 1
    for g in range(6):
        for law, cell in enumerate(tile[0, 0, g]):
            pair = [law+10, law+1]
            paths[:, 3:, :, g, cell] = pair[::-1] if g % 2 else pair
    previous = tmp_path / "previous"
    out = tmp_path / "out"
    for name in ("good", "constant"):
        if name == "constant":
            paths[:, 3:, :, :6] = [1, 2]
        np.savez_compressed(tmp_path / f"{name}.npz", xy=xy, hit=hit, eligible=np.ones_like(hit), paths=paths)
    for arm in ("Dense", "Fixed", "Learned", "Motion", "Persist"):
        for seed in (1, 2):
            folder = (previous if arm in M.REFERENCE else out) / f"{arm}_s{seed}"
            folder.mkdir(parents=True)
            for tick in M.SAVES:
                name = "good" if tick == 35000 else "constant"
                (folder / f"forecast_{tick}.npz").symlink_to(tmp_path / f"{name}.npz")
    M.track(out, previous)
    data = json.loads((out / "tracking.json").read_text())
    assert data["counts"]["last4"]["cross"]["forecast"] == [128]*4
    assert data["counts"]["pooled4"]["cross"]["paired"] == [128*7]*4
    assert len(data["runs"]) == 10
    for name, run in data["runs"].items():
        assert run["mean"]["last4"]["cross"]["accuracy16"] == pytest.approx(1/3)
        if name.startswith("Dense"):
            assert set(run["mean"]) == {"last4"}
        else:
            for span in M.SPANS:
                for cond in ("cross", "stay"):
                    assert run["by_save"]["35000"][span][cond]["adjusted"] == 1
                    assert run["by_save"]["40000"][span][cond]["adjusted"] == 0
                    assert run["mean"][span][cond]["adjusted"] == pytest.approx(1/6)
