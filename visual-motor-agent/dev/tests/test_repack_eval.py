"""The frozen reference moves to the last position when F gets its own vector."""
import hashlib

import numpy as np
import pytest

import repack_eval as R


def sample(folder):
    ticks = [0, 43, 44, 500]
    split = np.zeros(500, bool)
    split[43] = True
    arrays = {w+"_route": np.zeros((4, size), np.uint8) for w, size in R.ROWS.items()}
    arrays["A_route"][:] = np.array([3, 3, 4, 4], np.uint8)[:, None]
    arrays["F_route"][:] = 3
    np.savez(folder/"selection.npz", split=split, ticks=ticks, **arrays)
    ids = np.arange(R.C.vectors.PRIVATE, dtype=np.int64)
    frozen = np.full(len(ids), -1., np.float32)
    for t in ticks:
        values = np.zeros((3+int(t >= 44), len(ids)), np.float32)
        values[:, 0] = [0, 1, 2, 1][:len(values)]
        np.savez(folder/f"slow_{t}.npz", indices=ids, values=values)
        if t >= 44:
            values[3, 0] = t
        np.savez(folder/f"{t}.npz", indices=ids, values=values)
    return ticks, frozen


def test_growth_preserves_duplicate_copy_and_frozen_choice(tmp_path):
    ticks, frozen = sample(tmp_path)
    _, unique, records = R.inventory(tmp_path, ticks, frozen)
    base = hashlib.sha256(frozen.tobytes()).hexdigest()
    assert len(unique) == 6
    for (report, t), (names, key) in records.items():
        assert len(names) == 4+int(t >= 44)
        assert names[-1] == base
        assert names[key["A"][0]] == base
        if t < 44:
            assert names[key["F"][0]] == base
        elif report == "permanent_":
            assert names[key["F"][0]] == names[1] != base
        else:
            assert unique[names[key["F"][0]]][0] == t
    # Subsetting readings does not change the release time.
    _, _, later = R.inventory(tmp_path, [500], frozen)
    assert later["", 500][0] == records["", 500][0]


def test_rejects_a_forecast_slot_before_recruitment(tmp_path):
    ticks, frozen = sample(tmp_path)
    path = tmp_path/"selection.npz"
    with np.load(path) as f:
        data = dict(f)
    data["F_route"][1, 0] = 4
    np.savez(path, **data)
    with pytest.raises(ValueError, match="Unavailable"):
        R.inventory(tmp_path, ticks, frozen)
    data["split"][4] = True
    np.savez(path, **data)
    with pytest.raises(ValueError, match="log"):
        R.inventory(tmp_path, ticks, frozen)


def test_rejects_a_committed_snapshot_with_too_few_vectors(tmp_path):
    ticks, frozen = sample(tmp_path)
    with np.load(tmp_path/"slow_43.npz") as f:
        np.savez(tmp_path/"slow_44.npz", **dict(f))
    with pytest.raises(ValueError, match="recruitment"):
        R.inventory(tmp_path, ticks, frozen)


def test_fifth_prediction_competes_with_specialist_for_auto_and_joint():
    d = np.zeros((896, 16), np.uint8)
    f = d.copy()
    f[:, :3] = 1
    truths = dict(A=d+2, D=d, E=d+3, F=f)
    slots = []
    for i in range(5):
        s = {w: (np.full(896, 4-i), t) for w, t in truths.items()}
        s["F"] = np.full(896, abs(i-3)), f if i == 3 else d
        s["Discs"] = np.zeros(1024), np.tile([2, 1], (1024, 1))
        s["Breakout"] = np.zeros(1024), np.ones((1024, 2, 3), bool)
        slots.append(s)
    key = {w: np.full(size, 4, np.uint8) for w, size in R.ROWS.items()}
    key["F"][::2] = 3
    rows = R.N.table(slots, key, truths, {})
    assert rows["Key"]["choice"]["F"] == [0, 0, 0, 448, 448]
    assert rows["Key"]["DF"] == 1344 and rows["Key"]["pct"]["DF"] == 50
    assert rows["Auto"]["DF"] == 2688
    assert rows["Auto"]["choice"]["D"] == [0, 0, 0, 0, 896]
    assert rows["Auto"]["choice"]["F"] == [0, 0, 0, 896, 0]
    assert rows["Fourth"]["DF"] == 2688 and rows["Fifth"]["DF"] == 0
