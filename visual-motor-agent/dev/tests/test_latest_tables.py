"""Synthetic held-out forecasts, switch identities, late windows and reference reads."""
import json

import numpy as np
import pytest

import latest_tables as L


def test_group_rates_weight_recordings_and_assignments_equally():
    valid = np.ones((2, 3, 3, 3), bool)
    valid[0, 1:] = False
    valid[1, 1:, 1, -1] = False
    hit = np.zeros((2, 6, 3, 3, 3), bool)
    hit[0, 0, 0] = True
    hit[1, 1, 0] = True
    hit[:, 3] = valid
    hit[1, 5, :, :, 0] = True
    r = L.groups(hit, valid)
    assert r["first"]["accuracy"] == r["first"]["joint"] == [.5]*3
    assert r["one"]["accuracy"] == pytest.approx([1/6, 3/14, 1/6])
    assert r["one"]["joint"] == pytest.approx([1/6, .5, 1/6])
    assert r["two"]["accuracy"] == [0]*3
    assert r["later"]["accuracy"] == pytest.approx([1/12, 3/28, 1/12])
    assert r["unseen"]["joint"] == pytest.approx([1/3]*3)
    assert r["unseen"]["accuracy"][1] == pytest.approx(1/3+3/42)
    hit[0, 3, 1, 1, 0] = True
    with pytest.raises(ValueError, match="Ineligible"):
        L.groups(hit, valid)


def test_switch_turnover_uses_same_targets_and_handles_an_empty_subset():
    valid = np.array([1, 1, 1, 1, 1, 1, 0], bool)
    switch = np.array([1, 1, 1, 0, 0, 0, 0], bool)
    end = np.array([0, 1, 1, 1, 0, 0, 0], bool)
    dense = np.array([0, 1, 0, 0, 1, 0, 0], bool)
    # The same number of correct positions at both saves still allows replacements.
    result = L.turnover(switch, end, dense, valid)
    assert result["all"] == dict(eligible=6, switch=3, kept=2, lost=1, gained=1, retained=2/3)
    assert result["dense_missed"] == dict(eligible=4, switch=2, kept=1, lost=1, gained=1, retained=.5)
    empty = L.turnover(switch, end, switch, valid)["dense_missed"]
    assert empty["switch"] == 0 and empty["retained"] is None and empty["gained"] == 1


def test_saves_cover_two_disjoint_late_windows():
    assert L.SAVES == (10000, 20000, 25000, 30000, 35000, 40000, 45000, 50000, 55000, 60000,
                       120000, 240000, 360000, 455000, 460000, 465000, 470000, 475000, 480000)
    assert L.LATE[60000] == L.SAVES[4:10] and L.LATE[480000] == L.SAVES[-6:]


def record(hit):
    valid = np.ones_like(hit)
    return dict(hit=hit, eligible=valid, joint=hit.all(-1), joint_eligible=valid.all(-1))


def test_reject_wrong_masks(tmp_path):
    hit = np.ones((4, 6, 128, 3, 3), bool)
    valid = hit[:, 0].copy()
    masks = L.S.Masks(valid, valid[:, :, 1], valid[:, :, 1])
    data = record(hit)
    data["eligible"][1, 2, 3, 0, 1] = False
    path = tmp_path / "bad.npz"
    np.savez_compressed(path, **data)
    with pytest.raises(ValueError, match="Inconsistent forecast"):
        L.read(path, masks)
    np.savez_compressed(tmp_path / "retention_s1_20000.npz", hit16=hit[:, :3, :, 1],
                        eligible16=np.zeros_like(hit[:, :3, :, 1]))
    with pytest.raises(ValueError, match="replay eligibility"):
        L.replay_scores(tmp_path, 1, masks)


def test_two_seed_archive_summary(tmp_path, monkeypatch):
    valid = np.ones((4, 128, 3, 3), bool)
    monkeypatch.setattr(L.S, "masks", lambda: L.S.Masks(valid, valid[:, :, 1], valid[:, :, 1]))
    correct = np.ones((4, 6, 128, 3, 3), bool)
    zero = ~correct
    dense = zero.copy()
    dense[:, :, :64] = True
    for name, hits in (("full", correct), ("empty", zero), ("base", dense),
                       ("unseen", correct[:, 3:]), ("misses", zero[:, 3:])):
        np.savez_compressed(tmp_path / f"{name}.npz", **record(hits))
    ids = np.zeros((*L.C.GRID, 2), np.uint8)
    ids[..., 1] = np.arange(1, 17)
    np.savez_compressed(tmp_path / "routes.npz", ids=ids, gains=np.full(ids.shape, .5, np.float32),
                        source=L.C.sources())
    out, previous, replay = (tmp_path / name for name in ("out", "previous", "replay"))
    for seed in (1, 2):
        folder = out / f"Latest_s{seed}"
        base = previous / f"Dense_s{seed}"
        prior = replay / f"Correct_s{seed}"
        for path in (folder, base, prior):
            path.mkdir(parents=True)
        (base / "forecast_60000.npz").symlink_to(tmp_path / "base.npz")
        for t in L.SAVES:
            # Only the first endpoint is high in the first six saves.
            # Only the second endpoint is low in the last six.
            on = t in (20000, 60000) or 455000 <= t < 480000
            key = "full" if on else "empty"
            (folder / f"forecast_{t}.npz").symlink_to(tmp_path / f"{key}.npz")
        for tick in L.ENDS:
            (folder / f"routes_{tick}.npz").symlink_to(tmp_path / "routes.npz")
            for draw in range(4):
                key = "unseen" if draw == 0 else "misses"
                (folder / f"shuffle_{tick}_{draw}.npz").symlink_to(tmp_path / f"{key}.npz")
        for tick in (20000, *L.LATE[60000]):
            hit = dense[:, :3, :, 1].copy()
            hit[:, 0] = tick == 20000
            np.savez_compressed(replay / f"retention_s{seed}_{tick}.npz",
                                hit16=hit, eligible16=np.ones_like(hit))
            if tick != 20000:
                (prior / f"normal_{tick}.npz").symlink_to(tmp_path / "unseen.npz")
    L.tables(out, previous, replay)
    result = json.loads((out / "summary.json").read_text())
    assert result["assignments"] == list(range(6))
    assert set(result["runs"]) == {"Latest_s1", "Latest_s2"}
    for run in result["runs"].values():
        assert run["dense"]["first"]["accuracy"] == [.5]*3
        assert len(run["by_save"]) == 19
        assert run["by_save"]["60000"]["unseen"]["joint"] == [1]*3
        assert run["means"]["60000"]["unseen"]["accuracy"] == [1/6]*3
        assert run["means"]["480000"]["first"]["accuracy"] == [5/6]*3
        assert run["turnover"]["60000"]["dense_missed"]["kept"] == 4*64*3
        assert run["turnover"]["480000"]["all"]["lost"] == 4*128*3
        assert run["replay"]["mean"]["first"]["joint"] == [None, 0, None]
        assert run["replay"]["mean"]["later"]["accuracy"] == [None, .5, None]
        assert run["replay"]["mean"]["unseen"]["accuracy"] == [1]*3
        switch = run["replay"]["by_save"]["20000"]
        assert "unseen" not in switch and switch["first"]["accuracy"] == [None, 1, None]
        assert run["shuffle"]["60000"]["shuffled"]["delta"] == [.75]*3
        assert run["shuffle"]["480000"]["shuffled"]["delta"] == [-.25]*3
        assert run["shuffle"]["480000"]["by_draw"]["0"]["joint_gained"] == [1]*3
        assert run["shuffle"]["480000"]["shuffled"]["changed"]["unordered"] == 1
