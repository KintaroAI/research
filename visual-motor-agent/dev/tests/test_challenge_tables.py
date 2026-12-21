"""Task 00233. Exercise timing, incumbent outcomes and matched readings on CPU."""
import json

import numpy as np
import pytest

import challenge_tables as T


def trace(folder, end, replace=True):
    starts = np.arange(end)
    starts = starts[starts % 500 <= 468]
    active = np.tile(np.uint8([0, 1, 19]), (len(starts), 1))
    origin = np.arange(end)
    origin = origin[(origin >= 39) & ((origin % 500 - 23) % 16 == 0) & (origin % 500 >= 23)]
    ids = np.tile(np.uint8([0, 1, 19, 2]), (len(origin), 1))
    errors = np.tile(np.float32([1, 2, 3, 2]), (len(origin), 1))
    errors[0, 3] = 4
    swap = np.full(len(origin), -1, np.int8)
    if replace:
        ids[1:, 2:] = [2, 3]
        active[17:, 2] = 2
        swap[0] = 2
    np.savez(folder / f"training_{end}.npz", starts=starts, ids=active,
             losses=np.zeros((*active.shape, 2), np.float32))
    np.savez(folder / f"contests_{end}.npz", origin=origin, ids=ids, errors=errors,
             after=active[np.searchsorted(starts, origin-23)+1], swap=swap)


def test_verdict_and_final_idle_tail(tmp_path):
    trace(tmp_path, 60000)
    data = T.traces(tmp_path, 60000, [0, 1, 19], False)
    stats = T.activity(60000, *data)
    assert stats["all"]["contests"] == 3599
    assert stats["all"]["updates"] == 56280
    assert stats["bins"][0]["contests"] == 299 and stats["bins"][1]["contests"] == 300
    assert stats["bins"][0]["active"][19] == 17
    assert stats["all"]["displaced"] == dict(best=0, middle=0, worst=1)
    assert stats["dominance"]["confirmed"] == 10000 and stats["core"]["ids"] == [0, 1, 2]
    assert stats["longest_lead"] == dict(id=0, start=48, end=59996, contests=3599)
    assert stats["idle_by_id"][19] == 56280-17 and stats["idle_by_id"][2] == 17
    assert stats["longest_idle"] == dict(id=3, updates=56280, first_update=1, last_update=56280)
    assert sum(stats["all"]["active_share"]) == pytest.approx(3)
    path = tmp_path / "training_60000.npz"
    with np.load(path) as f:
        rows = dict(f)
    rows["ids"][16, 2] = 2  # The challenger must miss the update that completes its own contest.
    np.savez(path, **rows)
    with pytest.raises(ValueError, match="wrong window"):
        T.traces(tmp_path, 60000, [0, 1, 19], False)


def test_rank_tie_and_repeated_stays():
    ids, errors = np.uint8([[6, 1, 4, 2]]), np.float32([[1, 1, 2, 1]])
    ranked = T.rank(ids, errors, np.int8([-1]), np.uint8([[1, 6, 4]]), False)
    np.testing.assert_array_equal(ranked, [[1, 6, 4]])
    T.rank(ids, errors, np.int8([1]), np.uint8([[1, 2, 4]]), True)
    with pytest.raises(ValueError, match="replacement"):
        T.rank(ids, errors, np.int8([0]), np.uint8([[2, 6, 4]]), False)

    # ID 3 wins twice on its first stay, including the verdict that removes it.
    # It wins once and then three consecutive times on a separate second stay.
    order = np.uint8([[0, 1, 2], [3, 0, 1], [3, 0, 1], [0, 1, 2], [3, 1, 0],
                      [0, 3, 1], [3, 1, 0], [3, 0, 1], [3, 1, 0]])
    outsiders = np.uint8([3, 4, 2, 3, 4, 5, 6, 7, 4])
    swap = np.int8([2, -1, 0, 2, -1, -1, -1, -1, 2])
    assert T.entrants(order, outsiders, swap) == dict(entries=3, observed=2, open=2, three_opportunities=1,
                                                       won=2, three_in_row=1, max_run=3, wins=6)


def test_same_id_for_both_bins_and_reversal():
    bins = [dict(start=i*5000, end=(i+1)*5000, win_share=[x, 1-x])
            for i, x in enumerate((.9, .05, 0., .9, .9))]
    result = T.stability(bins, "win_share", .9)
    assert result["ids"] == [1] and result["onset"] == 5000 and result["confirmed"] == 15000
    assert result["reversals"] == 1 and result["spells"][0]["reversed_at"] == 20000
    assert result["end_ids"] == [0]
    assert T.stability(bins[:2], "win_share", .9)["confirmed"] is None
    missed = T.catchup([0, 10], [-.1, -.03])
    assert missed["first"] is missed["sustained"] is None and not missed["stayed"]
    assert T.catchup([0, 10], [-.02, .25])["stayed"]


def test_both_budgets_and_matched_control(tmp_path, monkeypatch):
    valid = np.ones((4, 128, 3, 3), bool)
    masks = T.S.Masks(valid, valid[:, :, 0], valid[:, :, 0])
    monkeypatch.setattr(T.S, "masks", lambda: masks)
    for end in T.ENDS:
        trace(tmp_path, end)
    for n in (32, 64, 96):
        full = np.ones((4, 6, 128, 3, 3), bool)
        hit = full.copy()
        hit[:, :, n:] = False
        np.savez(tmp_path / f"{n}.npz", hit=hit, eligible=full, joint=hit.all(-1), joint_eligible=full.all(-1))
    for seed in T.SEEDS:
        dense = tmp_path / f"Dense_s{seed}"
        dense.mkdir()
        (dense / "forecast_60000.npz").symlink_to(tmp_path / "64.npz")
        for arm in T.ARMS:
            run = tmp_path / f"{arm}_s{seed}"
            run.mkdir()
            np.savez(run / "calibration.npz", errors=np.arange(20), selected=[0, 1, 19])
            for end in T.ENDS:
                for key in ("training", "contests"):
                    path = run / f"{key}_{end}.npz"
                    path.symlink_to(tmp_path / path.name)
                (run / f"leaders_{end}.npz").symlink_to(tmp_path / "64.npz")
            for t in T.STEPS:
                n = 64 if arm == "WarmRandom" or (arm == "Warm" and t == 400000) else 96
                if t == 0 or (arm == "Cold" and t in (1000, 10000)):
                    n = 32
                (run / f"forecast_{t}.npz").symlink_to(tmp_path / f"{n}.npz")
    for end in T.ENDS:
        T.tables(tmp_path, tmp_path, end)
    early, late = (json.loads((tmp_path / f"summary_{end}.json").read_text()) for end in T.ENDS)
    assert early["runs"]["Cold_s1"]["mean"] == late["runs"]["Cold_s1"]["early_mean"]
    assert late["checks"]["Warm_vs_WarmRandom"] and not late["checks"]["Cold_vs_ColdRandom"]
    assert late["checks"]["early_Warm_vs_WarmRandom"]
    for seed in T.SEEDS:
        run = late["runs"][f"Cold_s{seed}"]
        assert run["teams"]["0"] == [0, 1, 19] and run["teams"]["1000"] == [0, 1, 2]
        assert run["leader_gap"]["420000"]["first"]["accuracy"] == [-.25]*3
        assert len(run["activity"]["bins"]) == 84
        comp = late["comparison"][str(seed)]
        assert comp["early_unseen"] == early["comparison"][str(seed)]["unseen"]
        assert comp["unseen"]["Warm"]["gain"] == pytest.approx(5/24)
        assert comp["unseen"]["Warm"]["leave_one_out"] == pytest.approx([.2, .25, .2, .2, .2, .2])
        dense = comp["catchup"]["Dense"]["unseen"]
        assert dense["first"] == 5000 and not dense["stayed"] and dense["sustained"] == 20000
        assert comp["catchup"]["Warm"]["first"]["first"] == 0

    control = tmp_path / "WarmRandom_s1"
    for key in ("training", "contests"):
        (control / f"{key}_60000.npz").unlink()
    trace(control, 60000, replace=False)
    with pytest.raises(ValueError, match="Unmatched"):
        T.tables(tmp_path, tmp_path, 60000)
