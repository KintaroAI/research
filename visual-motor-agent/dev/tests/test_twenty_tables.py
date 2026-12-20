"""Task 00229. Artificial dispatches, rolling histories and matched controls."""
import json

import numpy as np
import pytest

import twenty_tables as T


def choices(shape):
    ids = np.zeros(shape, np.uint8)
    if shape[-1] == 2:
        ids[..., 1] = 19
    return ids, np.full(shape, 1/shape[-1], np.float32)


def test_dispatch_counts_weights_and_matched_recolorings():
    ids, gains = choices((4, 6, 128, 4, 2))
    ids[:, :3, :, 0] = [19, 0]  # Only rank changes.
    ids[..., 1:, :] = [1, 2]
    gains[..., 0], gains[..., 1] = .8, .2
    row = T.evaluation(ids, gains)
    assert row["recolored_change"] == 0
    assert row["used"] == 4 and row["peak"] == .375
    assert row["first_block"]["effective"] == pytest.approx(2.)
    assert row["first_block"]["top_gain"] == pytest.approx(.8)
    assert row["first_block"]["counts"][19] == 4*6*128
    ids[:, 0, :, 0] = [19, 2]  # Exactly five of fifteen assignment pairs differ.
    assert T.evaluation(ids, gains)["recolored_change"] == pytest.approx(1/3)
    T.validate(ids, gains, ids.shape)
    gains[0, 0, 0, 0] = [.2, .8]
    with pytest.raises(ValueError, match="weights"):
        T.validate(ids, gains, ids.shape)
    ids[0, 0, 0, 0] = [3, 3]
    with pytest.raises(ValueError, match="IDs"):
        T.validate(ids, gains, ids.shape)


def write_clip(path):
    ids, gains = choices((500, 2))
    ids = ids.astype(np.int8)
    ids[:23] = -1
    gains[:23] = 0
    ids[24:125] = [19, 0]   # The same two experts swapped ranks.
    ids[125:148] = [2, 3]   # First observation of the new visit.
    ids[148] = [4, 5]       # Pure current history and a mixed previous history.
    ids[149:] = [6, 7]      # First pair of pure histories in this visit.
    np.savez(path, ids=ids, gains=gains)


def test_boundary_belongs_to_transition_until_both_histories_fit(tmp_path):
    path = tmp_path / "trace.npz"
    write_clip(path)
    row = T.clip(path)
    assert row["within"] == dict(steps=404, changed=1, share=1/404)
    assert row["transition"] == dict(steps=72, changed=2, share=2/72)
    assert sum(row["usage"]["counts"]) == 2*477


def test_unrounded_thresholds_require_both_seeds_and_prior_acquisition():
    paired, runs = {}, {}
    for s in ("1", "2"):
        paired[s] = dict(unseen={r: dict(gain=.02) for r in T.REFERENCES},
                         first={a: dict(acquisition=.02, change=-.02) for a in T.ARMS})
        runs[f"Twenty_s{s}"] = dict(shuffle=dict(mean=dict(unseen=dict(delta=[0., .02, 0.]))))
    summary = dict(comparison=paired, runs=runs)
    assert all(T.checks(summary).values())
    paired["1"]["unseen"]["Solo"]["gain"] = .019999
    paired["2"]["first"]["Solo"]["change"] = -.02001
    paired["2"]["first"]["Twenty"]["acquisition"] = .015
    runs["Twenty_s2"]["shuffle"]["mean"]["unseen"]["delta"][1] = .01999
    passed = T.checks(summary)
    assert not passed["primary"] and passed["vs_Dense"]
    assert not passed["Solo_retained"] and passed["Solo_acquired"]
    assert not passed["Twenty_acquired"] and not passed["Twenty_retained"]
    assert not passed["routing"]


def test_two_seed_archive_summary(tmp_path, monkeypatch):
    valid = np.ones((4, 128, 3, 3), bool)
    monkeypatch.setattr(T.S, "masks", lambda: T.S.Masks(valid, valid[:, :, 1], valid[:, :, 1]))
    full = np.ones((4, 6, 128, 3, 3), bool)
    for n in (32, 64, 96):
        hit = full.copy()
        hit[:, :, n:] = False
        np.savez(tmp_path / f"{n}.npz", hit=hit, eligible=full, joint=hit.all(-1), joint_eligible=full.all(-1))
    out, previous, latest = (tmp_path / name for name in ("out", "previous", "latest"))
    starts = np.arange(60000)
    starts = starts[starts % 500 < 469]
    for seed in (1, 2):
        frozen = previous / f"Dense_s{seed}"
        frozen.mkdir(parents=True)
        (frozen / "forecast_60000.npz").symlink_to(tmp_path / "32.npz")
        for arm in (*T.ARMS, "Latest"):
            folder = (latest if arm == "Latest" else out) / f"{arm}_s{seed}"
            folder.mkdir(parents=True)
            k = 2 if arm == "Twenty" else 1
            for tick in T.SAVES:
                n = 96 if arm == "Twenty" and tick != 35000 else 64
                (folder / f"forecast_{tick}.npz").symlink_to(tmp_path / f"{n}.npz")
                if arm == "Latest":
                    continue
                ids, gains = choices((4, 6, 128, 4, k))
                if k == 2:
                    # Every start except the first differs only by rank.
                    ids[:, :, 1::2] = [19, 0]
                    ids[:, 3:, 0, 0] = [7, 8]
                np.savez(folder / f"routes_{tick}.npz", ids=ids, gains=gains)
            if arm in T.ARMS:
                ids, gains = choices((len(starts), k))
                np.savez(folder / "training.npz", starts=starts, ids=ids, gains=gains)
            if arm == "Twenty":
                np.save(folder / "source.npy", T.sources())
                for draw in T.S.DRAWS:
                    n = 64 if draw == 0 else 32
                    (folder / f"shuffle_60000_{draw}.npz").symlink_to(tmp_path / f"{n}.npz")
    for key in ("switch", "shades"):
        write_clip(out / f"{key}.npz")
    T.tables(out, previous, latest)
    result = json.loads((out / "summary.json").read_text())
    assert len(result["runs"]) == 8 and result["checks"]["primary"]
    for s in ("1", "2"):
        solo, twenty = (result["runs"][f"{arm}_s{s}"] for arm in T.ARMS)
        assert solo["mean"]["later"]["joint"] == [.5]*3
        assert twenty["mean"]["unseen"]["accuracy"] == pytest.approx([17/24]*3)
        assert twenty["turnover"]["dense_missed"]["kept"] == 4*64*3
        assert twenty["training"]["first"]["counts"][19] == 40*469
        assert twenty["training"]["later"]["counts"][19] == 80*469
        assert twenty["shuffle"]["mean"]["first"]["changed"] == 0
        assert twenty["shuffle"]["mean"]["unseen"]["changed"] == 2/(4*128)
        assert twenty["shuffle"]["mean"]["unseen"]["delta"] == [.75-.3125]*3
        gain = result["comparison"][s]["unseen"]["Solo"]
        assert gain["gain"] == pytest.approx(5/24)
        assert gain["by_save"] == [0., .25, .25, .25, .25, .25]
        assert gain["leave_one_out"] == pytest.approx([.25, .2, .2, .2, .2, .2])
    np.save(out / "Twenty_s1" / "source.npy", np.zeros((4, 4, 6, 128), np.uint8))
    with pytest.raises(ValueError, match="cycles"):
        T.tables(out, previous, latest)
