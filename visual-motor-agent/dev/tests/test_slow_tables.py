"""Synthetic cases for task 00228. No experiment recordings or checkpoints."""
import json

import numpy as np
import pytest

import slow_tables as A


def test_pair_agreement_observes_only_initial_block_and_ignores_order(tmp_path):
    live, slow = tmp_path / "live", tmp_path / "slow"
    live.mkdir()
    slow.mkdir()
    ids = np.empty((*A.C.GRID, 2), dtype=np.uint8)
    ids[:] = [13, 19]
    np.savez_compressed(live / "routes_60000.npz", ids=ids)
    ids[:] = [19, 13]
    ids[..., 1:, :, :] = [3, 7]        # The last three blocks are irrelevant.
    ids[..., 0, ::4, 1] = 4            # One of every four first-block tiles differs.
    np.savez_compressed(slow / "routes_60000.npz", ids=ids)
    assert A.pair_match(slow, live, 60000) == .75
    np.savez_compressed(slow / "routes_60000.npz", ids=ids[:, :1])
    with pytest.raises(ValueError, match="dimensions"):
        A.pair_match(slow, live, 60000)


def fixture_run(first, early, late):
    def groups(x):
        return {g: dict(accuracy=[0., x + i*.1, 1.]) for i, g in enumerate(A.L.COMPARISONS)}
    rows = {"20000": groups(first)}
    means = {}
    for end, values in zip(A.L.ENDS, (early, late)):
        for tick, value in zip(A.L.LATE[end], values, strict=True):
            rows[str(tick)] = groups(value)
        means[str(end)] = groups(float(np.mean(values)))
    return dict(by_save=rows, dense=groups(.1), replay=dict(mean=groups(.2)), means=means)


def test_population_sd_of_six_scores_and_own_switch_reference():
    slow = fixture_run(.23, [.1, .3]*3, [.35]*6)
    live = fixture_run(.11, [.15]*6, [.4, .2]*3)
    comp = A.comparison(slow, live, {"60000": .9, "480000": .6})
    for g in A.L.COMPARISONS:
        assert comp["periods"]["60000"][g] == pytest.approx(
            dict(slow_sd=.1, live_sd=0., vs_live=.05, vs_dense=.1, vs_replay=0.))
        assert comp["periods"]["480000"][g] == pytest.approx(
            dict(slow_sd=0., live_sd=.1, vs_live=.05, vs_dense=.25, vs_replay=.15))
    assert comp["first"]["Slow"] == pytest.approx({"acquisition": .13, "60000": -.03, "480000": .12})
    assert comp["first"]["Latest"] == pytest.approx({"acquisition": .01, "60000": .04, "480000": .19})
    assert comp["pair_match"] == {"60000": .9, "480000": .6}


def test_criteria_apply_to_every_group_and_seed():
    paired, runs = {}, {}
    for seed in (1, 2):
        paired[str(seed)] = A.comparison(fixture_run(.2, [.1]*6, [.3]*6),
                                         fixture_run(.1, [.2]*6, [.2]*6), {})
        for arm in ("Slow", "Latest"):
            runs[f"{arm}_s{seed}"] = dict(shuffle={str(t): dict(shuffled=dict(delta=[0, .02, 0]))
                                                   for t in A.L.ENDS})
    summary = dict(comparison=paired, runs=runs)
    passed = A.checks(summary)
    assert passed["broad_benefit"] and passed["Slow_acquired"] and not passed["Slow_retained"]
    assert not passed["Latest_acquired"] and not passed["Latest_retained"]
    assert passed["Slow_shuffle_60000"]
    paired["2"]["periods"]["480000"]["unseen"]["vs_dense"] = .019999
    runs["Slow_s2"]["shuffle"]["60000"]["shuffled"]["delta"][1] = .01
    for row in paired.values():
        row["first"]["Slow"]["60000"] = -.02
    passed = A.checks(summary)
    assert not passed["broad_benefit"] and not passed["unseen_vs_dense"]
    assert passed["unseen_vs_live"] and passed["Slow_retained"]
    assert not passed["Slow_shuffle_60000"] and passed["Slow_shuffle_480000"]


def record(hit):
    valid = np.ones_like(hit)
    return dict(hit=hit, eligible=valid, joint=hit.all(-1), joint_eligible=valid.all(-1))


def test_archive_summary_keeps_live_slow_and_controls_separate(tmp_path, monkeypatch):
    valid = np.ones((4, 128, 3, 3), bool)
    monkeypatch.setattr(A.S, "masks", lambda: A.S.Masks(valid, valid[:, :, 1], valid[:, :, 1]))
    full = np.ones((4, 6, 128, 3, 3), bool)
    base = full.copy()
    base[:, :, 32:] = False
    for name, hits in (("dense", base), ("good", full), ("bad", ~full), ("subset", base[:, 3:])):
        np.savez_compressed(tmp_path / f"{name}.npz", **record(hits))
    source = A.C.sources()
    ids = np.zeros((*A.C.GRID, 2), np.uint8)
    ids[..., 1] = np.arange(1, 17)
    for name, offset in (("Latest", 0), ("Slow", 1)):
        np.savez_compressed(tmp_path / f"{name}.npz", ids=ids+offset, gains=np.full(ids.shape, .5, np.float32),
                            source=source)
    out, previous, replay, latest = (tmp_path / n for n in ("out", "previous", "replay", "latest"))
    for seed in (1, 2):
        dense, old = previous / f"Dense_s{seed}", replay / f"Correct_s{seed}"
        dense.mkdir(parents=True)
        old.mkdir(parents=True)
        (dense / "forecast_60000.npz").symlink_to(tmp_path / "dense.npz")
        for t in (20000, *A.L.LATE[60000]):
            np.savez_compressed(replay / f"retention_s{seed}_{t}.npz", hit16=base[:, :3, :, 1],
                                eligible16=full[:, :3, :, 1])
            if t > 20000:
                (old / f"normal_{t}.npz").symlink_to(tmp_path / "subset.npz")
        for name, root in (("Latest", latest), ("Slow", out)):
            folder = root / f"{name}_s{seed}"
            folder.mkdir(parents=True)
            for t in A.L.SAVES:
                good = name == "Slow" and t != 60000
                key = "good" if good else "bad"
                (folder / f"forecast_{t}.npz").symlink_to(tmp_path / f"{key}.npz")
            for t in A.L.ENDS:
                (folder / f"routes_{t}.npz").symlink_to(tmp_path / f"{name}.npz")
                for draw in range(4):
                    (folder / f"shuffle_{t}_{draw}.npz").symlink_to(tmp_path / "subset.npz")
    A.tables(out, previous, replay, latest)
    result = json.loads((out / "summary.json").read_text())
    assert len(result["runs"]) == 4 and A.checks(result)["broad_benefit"]
    for s in ("1", "2"):
        slow, live = (result["runs"][f"{name}_s{s}"] for name in ("Slow", "Latest"))
        assert slow["dense"] == live["dense"] and slow["replay"] == live["replay"]
        assert len(slow["by_save"]) == len(live["by_save"]) == 19
        assert slow["means"]["60000"]["first"]["accuracy"] == [5/6]*3
        assert live["means"]["60000"]["first"]["accuracy"] == [0]*3
        assert slow["turnover"]["480000"]["dense_missed"]["kept"] == 4*96*3
        assert slow["turnover"]["60000"]["all"]["lost"] == 4*128*3
        assert live["turnover"]["60000"]["all"]["retained"] is None
        assert slow["shuffle"]["480000"]["shuffled"]["delta"] == [.75]*3
        assert live["shuffle"]["480000"]["shuffled"]["delta"] == [-.25]*3
        comp = result["comparison"][s]
        assert comp["pair_match"] == {"60000": 0., "480000": 0.}
        assert comp["periods"]["480000"]["later"]["vs_dense"] == .75
