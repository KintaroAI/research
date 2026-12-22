"""CPU checks for open joint readings and conditional 48k confirmation."""
import json

import numpy as np
import pytest

import cross_data
import joint_scores as S


def trial(passed):
    return dict(pct=dict(A=70., D=80., Discs=45., joint=60. if passed else 59.9999))


def test_gates_are_joint_and_unrounded():
    assert S.passes(trial(True))
    for key in ("D", "joint", "Discs"):
        row = trial(True)
        row["pct"][key] = np.nextafter(row["pct"][key], 0.)
        assert not S.passes(row)
    # Falling short on different metrics at different times cannot earn continuation.
    a, b = trial(True), trial(True)
    a["pct"]["D"] = 79.
    b["pct"]["Discs"] = 44.
    rows = {"0": trial(True), "500": a, "12000": b, "24000": trial(False), "48000": trial(True)}
    assert not S.continue_trial(rows)
    rows["6000"] = trial(True)
    assert S.continue_trial(rows)


def test_real_threshold_counts():
    cells = dict(total=14336, A=11000, D=11469)
    different = dict(total=13349, both=8010)
    pairs = dict(all=cells, disagree=different)
    food = dict(n=2048, hits=922)
    assert S.passes(dict(pct=S.percentages(pairs, food)))
    for item, key in ((cells, "D"), (different, "both"), (food, "hits")):
        item[key] -= 1
        assert not S.passes(dict(pct=S.percentages(pairs, food)))
        item[key] += 1
    different["total"] = 14336
    with pytest.raises(ValueError, match="denominators"):
        S.percentages(pairs, food)


def test_open_cells_and_disagreements(tmp_path, monkeypatch):
    pixels = {k: cross_data.render(cross_data.exam(k)["future"][:, :, 6]) for k in ("A", "D")}
    images = np.zeros((1024, 64, 64), np.uint8)
    images[:, 5, 7] = 139
    motion = dict(food=dict(n=2048, hits=1024, misses=17), poison=dict(n=2048, hits=1184))

    def read(x):
        assert x.shape == (1024, 8, 64, 64)
        np.testing.assert_array_equal(x[:, 7], images)
        return motion

    monkeypatch.setattr(S.cross_discs, "score", read)
    path = tmp_path/"500.npz"
    target = S.C.targets()
    np.savez(path, **pixels, Discs=images, D_video=pixels["D"][:, 0])
    row = S.score(path, target)
    assert row["pct"] == dict(A=100., D=100., joint=100., Discs=50.)
    assert row["pairs"]["all"]["both_frames"] == 896
    assert row["pairs"]["disagree"]["both_clear"] == 13349
    assert row["A"]["clear_correct"] == row["D"]["correct"] == 14336
    assert row["Discs"] == motion and S.passes(row)
    # Repeating the same D answer in both views wins on the shared cells only.
    np.savez(path, A=pixels["D"], D=pixels["D"], Discs=images)
    row = S.score(path, target)
    assert row["pairs"]["all"]["both"] == row["A"]["correct"] == 987
    assert row["A"]["opposite"] == 14336 and row["D"]["opposite"] == 987
    assert row["pct"]["joint"] == 0. and row["pct"]["D"] == 100.
    assert all(x["disagree"]["both"] == 0 for x in row["pairs"]["ages"].values())
    np.savez(path, A=pixels["A"], D=pixels["D"][0], Discs=images)
    with pytest.raises(ValueError, match="D images"):
        S.score(path, target)
    np.savez(path, **pixels, Discs=images.astype(np.int16))
    with pytest.raises(ValueError, match="Discs images"):
        S.score(path, target)


def setup_trial(tmp_path, saves, passing, monkeypatch):
    folder = tmp_path/"Run"
    folder.mkdir()
    (folder/"info.json").write_text(json.dumps(dict(saves=saves)))
    monkeypatch.setattr(S, "score", lambda path, targets: trial(int(path.stem) in passing))
    baseline = tmp_path/"baseline"
    baseline.mkdir()
    common = (0, 500, 3000, 12000, 24000, 48000, 72000, 96000)
    pairs = dict(all=dict(total=14336, A=7168, D=10752), disagree=dict(total=13349, both=1000))
    old = dict(saves=common, checkpoints={}, results=dict(Discs={}))
    for t in common:
        old["checkpoints"][str(t)] = dict(pct=dict(A=50., D=75., Discs=50.), pairs=pairs)
        old["results"]["Discs"][f"forecast_{t}"] = dict(food=dict(n=2048, hits=1024))
    (baseline/"summary.json").write_text(json.dumps(dict(arms=dict(Gentle=old))))
    return baseline


@pytest.mark.parametrize("passing, first, confirmed", [
    ({0}, None, False), ({3000, 48000}, 3000, False), ({24000}, 24000, False),
    ({500, 6000, 24000, 48000}, 500, True), ({24000, 48000}, 24000, True),
])
def test_reports_common_times_and_requires_both_late_passes(tmp_path, monkeypatch, passing, first, confirmed):
    saves = (*S.SAVES, 48000) if first else S.SAVES
    baseline = setup_trial(tmp_path, saves, passing, monkeypatch)
    report = S.tables(tmp_path, baseline)
    assert S.tables(tmp_path, baseline) == report == json.loads((tmp_path/"summary.json").read_text())
    assert list(report["rows"]) == [str(t) for t in saves]
    assert report["first_pass"] == first and report["confirmed"] is confirmed
    assert list(report["baseline"]) == [str(t) for t in saves if t != 6000]
    assert report["baseline"]["12000"]["joint"] == 100*1000/13349
    passing.symmetric_difference_update({0})
    with pytest.raises(ValueError, match="Different archived"):
        S.tables(tmp_path, baseline)


@pytest.mark.parametrize("saves, passing", [(S.SAVES, {500}), ((*S.SAVES, 48000), {48000})])
def test_fail_on_extra_or_missing_confirmation(tmp_path, monkeypatch, saves, passing):
    baseline = setup_trial(tmp_path, saves, passing, monkeypatch)
    with pytest.raises(ValueError, match="Confirmation"):
        S.tables(tmp_path, baseline)
    assert not (tmp_path/"summary.json").exists()
