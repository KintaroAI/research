"""Task 00232. Verify sixteen-tick schedules, equal weighting and matched controls."""
import json

import numpy as np
import pytest

import clock_tables as C


def schedule_ids(times, draw):
    # A synthetic clock alternates adjacent periods using draw-specific pairs.
    first = ((times//16)%2)*2 + 4*draw
    return np.stack((first, first+1), -1).astype(np.uint8)


def put(path, ids, **data):
    np.savez(path, ids=ids, gains=np.full(ids.shape, .5, np.float32), **data)


def write_schedule(folder, d):
    t = (500*np.repeat(np.arange(16), 8) + np.tile(np.arange(63, 449, 55), 16))[:, None]
    ids = schedule_ids(t + np.arange(0, 32, 8), d)
    put(folder / f"schedule_{d}.npz", np.broadcast_to(ids, (4, 6, 128, 4, 2)))


def test_clocks_follow_observation_time_across_episodes_and_assignments(tmp_path):
    path = tmp_path / "training_60000.npz"
    starts = np.arange(60000)
    starts = starts[starts % 500 < 469]
    ids = schedule_ids(starts+23, 0)
    put(path, ids, starts=starts)
    row = C.training(tmp_path, 60000)
    assert sum(row["all"]["counts"]) == 2*120*469
    put(path, schedule_ids(starts+31, 0), starts=starts)
    with pytest.raises(ValueError, match="sixteen-tick"):
        C.training(tmp_path, 60000)

    write_schedule(tmp_path, 0)
    ids, gains = C.schedule(tmp_path, 0)
    ids[0, 0, 0, 0] = [8, 9]
    put(tmp_path / "schedule_0.npz", ids)
    with pytest.raises(ValueError, match="recolorings"):
        C.schedule(tmp_path, 0)
    ids[0, :, 0, 1] = [8, 9]  # Observations 71 and 79 belong to the same interval.
    ids[0, 0, 0, 0] = ids[0, 1, 0, 0]
    put(tmp_path / "schedule_0.npz", ids)
    with pytest.raises(ValueError, match="sixteen-tick"):
        C.schedule(tmp_path, 0)
    gains[..., 0], gains[..., 1] = .6, .4
    with pytest.raises(ValueError, match="equal"):
        C.verify_pairs(ids, gains, ids.shape)


def test_signed_thresholds_and_retention_both_seeds():
    comparisons = {str(s): dict(unseen={arm: dict(gain=.02) for arm in C.REFS},
                                first={arm: dict(acquisition=.02, change=-.02, early_change=0.)
                                       for arm in C.ARMS}) for s in (1, 2)}
    flags = C.checks(comparisons)
    assert flags["Clock_vs_Random"] and not flags["Random_vs_Clock"] and flags["Clock_retained"]
    comparisons["1"]["unseen"]["Random"]["gain"] = .019999
    comparisons["2"]["first"]["Clock"]["early_change"] = -.020001
    comparisons["1"]["first"]["Solo"]["acquisition"] = .019
    for row in comparisons.values():
        row["unseen"]["Twenty"]["gain"] = -.02
    flags = C.checks(comparisons)
    assert flags["primary"] and flags["Twenty_vs_Clock"] and not flags["Clock_vs_Twenty"]
    assert not flags["Clock_vs_Random"] and flags["Clock_acquired"] and not flags["Clock_retained"]
    assert not flags["Solo_acquired"] and not flags["Solo_retained"]


def controls(root, end, masks):
    root.mkdir()
    runs = {}
    for arm, value in zip(C.REFS, (.75, .5, .25, .25), strict=True):
        row = {g: dict(accuracy=[value]*3, joint=[value]*3) for g in C.GROUPS}
        for s in (1, 2):
            scores = dict(mean=row)
            if arm != "Dense":
                scores["by_save"] = {str(t): row for t in C.SAVES[end]}
                if end == C.LONG:
                    scores["early_mean"] = row
            runs[f"{arm}_s{s}"] = scores
    data = dict(end=end, recordings=C.W.OPEN_SEEDS, assignments=list(range(6)), horizons=[8, 16, 32],
                draws=[0, 1, 2, 3], counts=C.S.counts(masks), saves=C.SAVES[end], runs=runs)
    (root / "summary.json").write_text(json.dumps(data))


def test_draw_save_means_and_clock_turnover(tmp_path, monkeypatch):
    valid = np.ones((4, 128, 3, 3), bool)
    masks = C.S.Masks(valid, valid[:, :, 0], valid[:, :, 0])
    monkeypatch.setattr(C.S, "masks", lambda: masks)
    random, long, out = (tmp_path / key for key in ("random", "long", "out"))
    controls(random, 60000, masks)
    controls(long, 480000, masks)
    out.mkdir()
    for n in (32, 64, 96):
        full = np.ones((4, 6, 128, 3, 3), bool)
        hit = full.copy()
        hit[:, :, n:] = False
        np.savez(tmp_path / f"{n}.npz", hit=hit, eligible=full, joint=hit.all(-1), joint_eligible=full.all(-1))
    for s in (1, 2):
        root = out / f"Clock_s{s}"
        root.mkdir()
        for end in C.L.ENDS:
            starts = np.arange(end)
            starts = starts[starts % 500 < 469]
            put(root / f"training_{end}.npz", schedule_ids(starts+23, 0), starts=starts)
        for d in range(4):
            write_schedule(root, d)
            for t in C.SAVES[480000]:
                n = (32, 64, 64, 96)[d] if t <= 60000 else 96
                if t == 460000:
                    n = 64
                (root / f"forecast_{t}_{d}.npz").symlink_to(tmp_path / f"{n}.npz")
    ids = schedule_ids(np.arange(500), 0).astype(np.int8)
    ids[:23] = -1
    ids[32:48] = ids[31]  # A repeated pair must not count as a switch.
    gains = np.full(ids.shape, .5, np.float32)
    gains[:23] = 0.
    for name in C.CLIPS:
        np.savez(out / f"{name}.npz", ids=ids, gains=gains)
    C.tables(out, random, 60000)
    C.tables(out, random, 480000, long)
    a, b = (json.loads((out / f"summary_{end}.json").read_text()) for end in C.L.ENDS)
    assert a["checks"]["primary"] and a["checks"]["Clock_vs_Solo"]
    assert not a["checks"]["Clock_vs_Random"] and not a["checks"]["Random_vs_Clock"]
    assert b["checks"]["Random_vs_Clock"] is False and b["checks"]["Clock_vs_Random"]
    assert b["clips"]["switch"] == a["clips"]["shades"]
    assert a["clips"]["switch"]["all"] == dict(changed=28, steps=476, share=28/476)
    for seed in ("1", "2"):
        early, late = (report["runs"][f"Clock_s{seed}"] for report in (a, b))
        assert early["mean"]["unseen"]["joint"] == [.5]*3
        assert late["early_mean"] == early["mean"]
        assert late["mean"]["later"]["accuracy"] == pytest.approx([17/24]*3)
        assert sum(late["routing"]["counts"]) == 4*24576
        assert early["by_draw"]["0"]["mean"]["unseen"]["accuracy"] == [.25]*3
        assert a["comparison"][seed]["unseen"]["Twenty"]["by_draw"] == [-.5, -.25, -.25, 0.]
        row = b["comparison"][seed]["unseen"]["Random"]
        assert row["gain"] == pytest.approx(5/24)
        assert row["by_save"] == [.25, 0., .25, .25, .25, .25]
        assert row["leave_one_out"] == pytest.approx([.2, .25, .2, .2, .2, .2])
        assert b["comparison"][seed]["growth"]["Clock"]["first"]["gain"] == pytest.approx(5/24)
    ids[48:64] = [4, 5]
    np.savez(out / "switch.npz", ids=ids, gains=gains)
    with pytest.raises(ValueError, match="between"):
        C.clips(out)
