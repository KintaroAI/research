"""Tasks 00230–00231. Paired router and continuation readings on synthetic archives."""
import json

import numpy as np
import pytest

import router_tables as R


def choices(shape):
    ids = np.zeros(shape, np.uint8)
    if shape[-1] == 2:
        ids[..., 1] = 7
    return ids, np.full(shape, 1/shape[-1], np.float32)


def trace(path, start, end, k):
    starts = np.arange(start, end)
    starts = starts[starts % 500 < 469]
    ids, gains = choices((len(starts), k))
    if k == 2:
        ids[starts >= 420000] = [5, 6]
        ids[starts >= 455000] = [6, 7]
    np.savez(path / "training.npz", starts=starts, ids=ids, gains=gains)


def clip(path):
    ids, gains = choices((500, 2))
    ids = ids.astype(np.int8)
    ids[:23], gains[:23] = -1, 0.
    ids[24:125] = [7, 0]  # Rank swap only
    ids[125:149] = [6, 7]
    np.savez(path, ids=ids, gains=gains, frames=np.zeros((500, 1), np.uint8))


def test_training_suffix_uses_absolute_starts_and_only_one_prefix(tmp_path):
    trace(tmp_path, 0, 60000, 2)
    with pytest.raises(ValueError, match="training windows"):
        R.training(tmp_path, tmp_path, 480000, 2)
    with pytest.raises(ValueError, match="random"):
        R.tables(tmp_path, tmp_path, tmp_path, 480000)


def test_threshold_both_seeds_all_periods_and_directed_contrasts():
    comparisons, runs = {}, {}
    for s in ("1", "2"):
        comparisons[s] = dict(unseen=dict(Random=dict(gain=.02)), random_unseen=dict(Twenty=dict(gain=-.02)),
                              growth={a: dict(unseen=dict(gain=.02)) for a in R.ARMS},
                              first={a: dict(change=-.02, early_change=0., acquisition=.02) for a in R.ARMS})
        for a in R.ROUTED:
            runs[f"{a}_s{s}"] = dict(shuffle=dict(mean=dict(unseen=dict(delta=[0., .02, 0.]))))
    summary = dict(end=480000, comparison=comparisons, runs=runs)
    checks = R.checks(summary)
    assert checks["primary"] and checks["Twenty_vs_Random"] and not checks["Random_vs_Twenty"]
    assert checks["Twenty_routing"] and checks["Random_retained"]
    comparisons["1"]["first"]["Random"]["early_change"] = -.02000001
    comparisons["2"]["first"]["Solo"]["acquisition"] = .01999
    comparisons["2"]["growth"]["Twenty"]["unseen"]["gain"] = .01999
    runs["Twenty_s2"]["shuffle"]["mean"]["unseen"]["delta"][1] = .01999
    checks = R.checks(summary)
    assert not checks["primary"] and not checks["Twenty_routing"]
    assert not checks["Random_retained"] and checks["Random_acquired"]
    assert not checks["Solo_retained"] and not checks["Solo_acquired"]
    assert R.checks(dict(summary, end=60000))["primary"]


def test_both_budget_tables_and_matched_omissions(tmp_path, monkeypatch):
    valid = np.ones((4, 128, 3, 3), bool)
    monkeypatch.setattr(R.S, "masks", lambda: R.S.Masks(valid, valid[:, :, 1], valid[:, :, 1]))
    full = np.ones((4, 6, 128, 3, 3), bool)
    for n in (32, 64, 96):
        hit = full.copy()
        hit[:, :, n:] = False
        np.savez(tmp_path / f"{n}.npz", hit=hit, eligible=full, joint=hit.all(-1), joint_eligible=full.all(-1))
    dense, twenty, random, latest, out = (tmp_path / key for key in ("dense", "twenty", "random", "latest", "out"))
    for seed in (1, 2):
        d = dense / f"Dense_s{seed}"
        d.mkdir(parents=True)
        (d / "forecast_60000.npz").symlink_to(tmp_path / "32.npz")
        for arm, prefix in (("Twenty", twenty), ("Solo", twenty), ("Random", random), ("Latest", latest)):
            k = 2 if arm in R.ROUTED else 1
            for start, end, root in ((0, 60000, prefix), (60000, 480000, latest if arm == "Latest" else out)):
                folder = root / f"{arm}_s{seed}"
                folder.mkdir(parents=True, exist_ok=True)
                for t in R.SAVES[end]:
                    if t <= start:
                        continue
                    n = 64 if arm == "Random" else 32
                    if arm == "Twenty":
                        n = 96 if t == 20000 or (t >= 455000 and t != 460000) else 64
                    (folder / f"forecast_{t}.npz").symlink_to(tmp_path / f"{n}.npz")
                    if arm == "Latest":
                        continue
                    ids, gains = choices((4, 6, 128, 4, k))
                    if k == 2:
                        ids[:, 3:, 0, 0] = [3, 4]
                        if end == 480000:
                            ids[..., 1:, :] = [8, 9]  # The gate sees its own predictions.
                    np.savez(folder / f"routes_{t}.npz", ids=ids, gains=gains)
                if arm != "Latest":
                    trace(folder, start, end, k)
                if k == 2:
                    np.save(folder / "source.npy", R.T.sources())
                    for d in R.S.DRAWS:
                        n = 64 if end == 60000 else 32
                        (folder / f"shuffle_{end}_{d}.npz").symlink_to(tmp_path / f"{n}.npz")
    for name in ("switch", "shades"):
        for arm, root in (("Twenty", twenty), ("Random", random)):
            clip(root / f"{name}.npz")
            clip(out / f"{arm}_{name}.npz")
    R.tables(random, twenty, dense, 60000)
    early = json.loads((random / "summary.json").read_text())
    assert not early["checks"]["primary"] and early["checks"]["Random_vs_Solo"]
    R.tables(out, twenty, dense, 480000, random, latest)
    long = json.loads((out / "summary.json").read_text())
    assert long["checks"]["primary"] and long["checks"]["Twenty_vs_Random"]
    assert long["early_clips"] == early["clips"] == long["clips"]
    assert long["clips"]["Random"]["switch"]["within"]["changed"] == 1
    assert long["clips"]["Twenty"]["switch"]["transition"]["changed"] == 1
    for s in ("1", "2"):
        row = long["runs"][f"Twenty_s{s}"]
        assert row["early_mean"] == early["runs"][f"Twenty_s{s}"]["mean"]
        assert row["mean"]["first"]["accuracy"] == pytest.approx([17/24]*3)
        assert row["early_turnover"]["dense_missed"]["kept"] == 4*32*3
        assert row["turnover"]["dense_missed"]["kept"] == 4*64*3
        assert row["training"]["last25k"]["counts"][7] == 50*469
        assert row["training"]["last60k"]["counts"][6] == 120*469
        assert row["training"]["suffix"]["counts"][0] == 720*469
        assert sum(row["training"]["all"]["counts"]) == 2*960*469
        assert row["early_shuffle"]["mean"]["unseen"]["delta"] == [0.]*3
        assert row["shuffle"]["mean"]["unseen"]["delta"] == [.5]*3
        assert row["shuffle"]["mean"]["unseen"]["changed"] == 2/(128*4)
        changes = long["comparison"][s]
        diff = changes["growth"]["Twenty"]["unseen"]
        assert diff["gain"] == pytest.approx(5/24)
        assert diff["by_save"] == [.25, 0., .25, .25, .25, .25]
        assert diff["leave_one_out"] == pytest.approx([.2, .25, .2, .2, .2, .2])
        assert changes["unseen"]["Random"] == diff
        assert changes["random_unseen"]["Twenty"]["gain"] == -diff["gain"]

    ids, gains = choices((4, 6, 128, 4, 2))
    np.savez(random / "Random_s1/routes_35000.npz", ids=ids, gains=gains)
    with pytest.raises(ValueError, match="Frozen gate"):
        R.tables(random, twenty, dense, 60000)
