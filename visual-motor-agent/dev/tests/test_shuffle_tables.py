"""Synthetic shuffle scores, denominators and archived routing schedules."""
import json

import numpy as np
import pytest

import shuffle_tables as S


def test_paired_reversals_and_eligibility():
    valid = np.ones((1, 2, 3, 3), bool)
    valid[:, 1, :, 2] = False
    cross, near = (np.zeros((1, 2, 3), bool) for _ in range(2))
    cross[:, 1, 0], near[:, 1, 1] = True, True
    m = S.Masks(valid, cross, near)
    normal = np.zeros((1, 1, 2, 3, 3), bool)
    normal[:, :, 0] = True
    normal[:, :, 1, :, 0] = True
    trial = np.zeros_like(normal)
    trial[:, :, 0, :, :2] = True
    trial[:, :, 1, :, 1] = True
    assert S.counts(m) == dict(accuracy=[[5, 5, 5]], joint=[[1, 1, 1]], cross16=[1], near16=[1])
    ref = S.score(normal, m)
    assert ref == dict(accuracy=[.8]*3, joint=[1.]*3, cross16=1, near16=0)
    row = S.score(trial, m, normal)
    assert row == dict(accuracy=[.6]*3, joint=[0.]*3, cross16=0, near16=1,
                       lost=[.4]*3, gained=[.2]*3, both=[.4]*3, neither=[0.]*3, delta=[.2]*3)
    assert S.score(normal, m, trial)["delta"] == [-.2]*3
    assert S.score(trial, m, trial)["neither"] == [.4]*3
    trial[:, :, 1, :, 2] = True
    with pytest.raises(ValueError, match="ineligible"):
        S.score(trial, m)


def test_rates_average_each_recording_and_assignment_equally():
    valid = np.ones((2, 3, 3, 3), bool)
    valid[0, 1:] = False
    m = S.Masks(valid, valid[:, :, 1], valid[:, :, 1])
    hit = np.zeros((2, 3, 3, 3, 3), bool)
    hit[0, :, 0, 1] = True
    hit[1, 0, :, 2] = True
    row = S.score(hit, m)
    assert row["accuracy"] == row["joint"] == [0, .5, 1/6]
    assert row["near16"] == row["cross16"] == .5
    with pytest.raises(ValueError, match="eligible"):
        S.rate(np.ones((2, 3)), np.array([[2], [0]]))


def pattern(shape):
    ids = np.zeros((*shape, 2), np.uint8)
    ids[:] = [18, 19]
    ids[..., 1, :] = [19, 18]
    ids[..., [5, 7], 1, :] = [17, 18]
    active = np.zeros(shape, bool)
    active[..., :2] = True
    source = np.broadcast_to(np.arange(16, dtype=np.uint8), shape).copy()
    source[..., :2] = [1, 0]
    return ids, active, source


def test_changes_ignore_order_and_include_both_blank_slots():
    ids, active, source = pattern((1, 1, 1, 12, 16))
    # Only grids 5 and 7 differ. Each appears in three overlapping histories
    # and twice more as the blank slots in one pass.
    assert S.changes(ids, active, source) == pytest.approx(
        dict(observed=1/6, predicted=1/6, effective=10/32, all_tiles=20/512))
    # A singleton stays put but still contributes to the active denominator.
    active[..., 0, 1] = False
    source[..., 0, :2] = [0, 1]
    assert S.changes(ids, active, source)["observed"] == pytest.approx(2/11)
    for bad in ([1, 1, 2], [0, 1, 2], [1, 2, 0]):
        source[..., 2, :3] = bad
        with pytest.raises(ValueError, match="permutation"):
            S.changes(ids, active, source)


def record(hit):
    valid = np.ones_like(hit)
    return dict(hit=hit, eligible=valid, joint=hit.all(-1), joint_eligible=valid.all(-1))


def test_archive_aggregation_and_schema(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "SAVES", (35000, 60000))
    valid = np.ones((4, 128, 3, 3), bool)
    m = S.Masks(valid, valid[:, :, 1], valid[:, :, 1])
    monkeypatch.setattr(S, "masks", lambda: m)
    old, new = tmp_path / "archive", tmp_path / "output"
    old.mkdir()
    new.mkdir()
    ids, active, source = pattern((4, 3, 128, 12, 16))
    hit = np.zeros((4, 6, 128, 3, 3), bool)
    hit[:, 3:] = True
    paths = np.zeros((4, 6, 128, 8, 16, 2), np.uint8)
    paths[:, 3:, :, :6] = ids[:, :, :, :6]
    paths[:, 3:, :, 6:] = ids[:, :, :, 5:6]
    np.savez_compressed(old / "ablate.npz", **record(~hit))
    for tick in S.SAVES:
        np.savez_compressed(old / f"forecast_{tick}.npz", paths=paths, **record(hit))
        np.savez_compressed(new / f"routes_{tick}.npz", ids=ids, active=active, source=np.stack([source]*4))
        np.savez_compressed(new / f"removed_{tick}.npz", **record(~hit[:, 3:]))
        for draw in S.DRAWS:
            trial = hit[:, 3:].copy()
            if tick == 35000 and draw == 0:
                trial[:, :, :, 1] = False
            np.savez_compressed(new / f"shuffle_{tick}_{draw}.npz", **record(trial))
    run = S.summarize(new, old, m)
    assert run["mean"]["normal"]["accuracy"] == [1]*3
    assert run["mean"]["removed"]["lost"] == [1]*3
    assert run["mean"]["shuffled"]["accuracy"] == [1, .875, 1]
    assert run["mean"]["shuffled"]["delta"] == [0, .125, 0]
    assert run["by_save"]["35000"]["shuffled"]["delta"] == [0, .25, 0]
    assert run["by_draw"]["0"]["delta"] == [0, .5, 0]
    assert run["draws_by_save"]["35000"]["0"]["lost"] == [0, 1, 0]
    assert run["by_draw"]["2"]["changed"]["effective"] == 10/32
    monkeypatch.setattr(S, "summarize", lambda *args: run)
    S.tables(new, old, old, old)
    table = json.loads((new / "summary.json").read_text())
    assert set(table["runs"]) == {f"{arm}_s{s}" for arm in ("Fixed", "Persist", "Coop") for s in (1, 2)}
    assert table["runs"]["Persist_s2"] == run
    paths[0, 3, 0, 7, 0, 0] = 5
    with pytest.raises(ValueError, match="mismatch"):
        S.routes(new / "routes_35000.npz", paths[:, 3:])


def test_check_removal_pixels_as_well_as_scores(tmp_path):
    pixels = np.zeros((4, 6, 2), np.uint8)
    np.savez(tmp_path / "old.npz", images=pixels)
    pixels[0, 3] = 20
    np.savez(tmp_path / "new.npz", images=pixels[:, 3:])
    with np.load(tmp_path / "old.npz") as old, np.load(tmp_path / "new.npz") as new:
        with pytest.raises(ValueError, match="images"):
            S.verify_removal(new, old)
