from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import recovery_eval as E
import recovery_train as R
import recovery_verify as V


def test_plan_matches_original_order_and_tail():
    seq = R.plan()
    R.check_stream(seq)
    assert len(seq) == 2070
    for j in range(1, 26):
        first = (j-1)*82
        assert seq[first:first+80] == [("A", 1920+80*(j-1)+i) for i in range(80)]
        assert [s[0] for s in seq[first+80:first+82]] == ["Discs", "Discs"]
    old = [i for k, i in seq if k == "Discs"]
    assert len(set(old)) == 50 and min(old) >= 0 and max(old) < 960
    assert seq[-20:] == [("A", i) for i in range(3920, 3940)]
    with pytest.raises(ValueError):
        R.check_stream(seq[:-1]+[seq[0]])


def test_schedule_has_exactly_one_of_every_key():
    snapshots = [f"{arm}_{s}" for job, group in (("Early", ("Quarter",)),
                                                 ("Main", ("Quarter",)),
                                                 ("History", ("Split", "Slow")))
                 for arm in group for s in R.snapshots(job).values()]
    assert len(snapshots) == len(set(snapshots)) == 375
    assert sorted(snapshots) == sorted(E.keys())
    assert R.snapshots("Main")[572] == "07_pre"
    assert R.snapshots("Main")[2050] == "25_0"
    assert R.snapshots("Main")[2070] == "25_10000"
    assert R.snapshots("Early")[492] == "06_0"
    assert R.snapshots("Early")[512] == "06_10000"
    assert R.saves() == [0, *range(40000, 779000, 41000), 779000, 789000]


def test_restore_locations_and_overlapping_traces():
    paths = tuple(map(Path, ("out", "small", "dual", "long")))
    for arm in ("Quarter", "Split"):
        for j in range(1, 26):
            base, tick, raw, row = V.from_visit(*paths, arm, j)
            pos = [e for lo, hi in R.segments(raw.name) for e in range(lo, hi)]
            assert pos[row:row+3] == list(range(82*j-2, 82*j+1))
            assert tick == 41000*(j if j<=6 else j-6)-1000
            if arm == "Quarter" and j>6:
                assert base == raw == paths[0]/"Main"
            else:
                assert (base, tick) == R.source(raw.name, pos[row], *paths[1:])
    with pytest.raises(ValueError):
        V.from_visit(*paths, "Slow", 6)
    with pytest.raises(ValueError):
        V.from_visit(*paths, "Quarter", 26)


def test_restore_sets_lr_and_clock_even_midstream(tmp_path, monkeypatch):
    (tmp_path/"40000.pt").write_bytes(b"fixture")
    state = dict(updates=R.FORK+80*469, weights=torch.arange(3), moments=torch.ones(2, 3))
    monkeypatch.setattr(R.T, "checkpoint", lambda *args: state)
    bank = SimpleNamespace(rows=torch.zeros(1, 3, 3), steps=torch.zeros(1),
                           opt=SimpleNamespace(param_groups=[dict(lr=1.0)]))
    trainer = SimpleNamespace(bank=bank)
    R.restore(trainer, tmp_path, 40000, 80, False)
    assert bank.opt.param_groups[0]["lr"] == 7.5e-6
    assert bank.steps.item() == 938000
    assert torch.equal(bank.rows[0, 1:], state["moments"])
    assert torch.equal(bank.rows[0, 0], state["weights"])
    with pytest.raises(ValueError, match="clock"):
        R.restore(trainer, tmp_path, 40000, 81, False)


def test_boundary_checks_both_sides(tmp_path):
    parent = tmp_path/"DualReplay"
    future = tmp_path/"Visits"
    parent.mkdir()
    future.mkdir()
    hashes = np.arange(22*32, dtype=np.uint8).reshape(22, 32)
    loss = torch.arange(22*469*2, dtype=torch.float32).view(-1, 2)
    np.savez(parent/"training.npz", sha256=hashes[:2], losses=loss[:938].numpy())
    np.savez(future/"training.npz", sha256=hashes[2:], losses=loss[938:].numpy())
    R.match(parent, 0, 0, 490, 512, loss, hashes, "History", tmp_path)
    for i in (937, 938, len(loss)-1):
        bad = loss.clone()
        bad[i, 1] += 1
        with pytest.raises(AssertionError):
            R.match(parent, 0, 0, 490, 512, bad, hashes, "History", tmp_path)


def test_atomic_weight_snapshot(tmp_path):
    path = tmp_path/"w.pt"
    value = torch.arange(7)
    R.write_tensor(path, value, False)
    R.write_tensor(path, value, True)
    assert not path.with_suffix(".tmp").exists()
    with pytest.raises(AssertionError):
        R.write_tensor(path, value+1, True)


def test_forecasts_keep_all_ages_and_right_horizons(tmp_path):
    shape = (8, 64, 64)
    a = np.broadcast_to(np.arange(8, dtype=np.uint8)[:, None, None], (7, 128, *shape))
    d = np.broadcast_to(np.arange(8, dtype=np.uint8)[:, None, None], (1024, *shape))
    saved = E.select(a, d)
    assert np.all(saved["A"] == 6) and np.all(saved["Discs"] == 7)
    np.testing.assert_array_equal(saved["A_video"], a[:, 0])
    np.testing.assert_array_equal(saved["Discs_video"], d[0])
    with pytest.raises(ValueError):
        E.select(a[:6], d)
    path = tmp_path/"forecast.npz"
    E.record(path, saved, False)
    E.record(path, saved, True)
    saved["A"][6, 127, 0, 0] = 99
    with pytest.raises(AssertionError):
        E.record(path, saved, True)
