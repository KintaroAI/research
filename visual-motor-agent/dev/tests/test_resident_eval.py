"""Four available private predictors in both arms, two optimizer owners."""
import hashlib

import numpy as np
import pytest

import resident_eval as R


def sample(out):
    ids = np.arange(R.C.vectors.PRIVATE, dtype=np.int64)
    frozen = np.full(len(ids), -1., np.float32)
    routes = {w+"_route": np.zeros((2, size), np.uint8) for w, size in R.ROWS.items()}
    routes["A_route"][:] = 4
    routes["F_route"][:] = 3
    for arm in R.ARMS:
        folder = out/arm
        folder.mkdir()
        np.savez(folder/"selection.npz", ticks=np.array([0, 500]), **routes)
        for tick in (0, 500):
            values = np.zeros((4, len(ids)), np.float32)
            values[:, 0] = [1, 2, 3, 4]
            if tick and arm == "Replace":
                values[0, 0] = 5
            np.savez(folder/f"slow_{tick}.npz", indices=ids, values=values)
            if tick:
                values[3, 0] = 6
            np.savez(folder/f"{tick}.npz", indices=ids, values=values)
    return ids, frozen


def test_cross_arm_deduplication_keeps_each_available_slot(tmp_path):
    ids, frozen = sample(tmp_path)
    found, unique, records = R.inventory(tmp_path, R.ARMS, [0, 500], frozen)
    np.testing.assert_array_equal(found, ids, strict=True)
    assert len(unique) == 7 and len(records) == 8
    for (arm, report, tick), (names, key) in records.items():
        assert len(names) == 5
        assert names[key["A"][0]] == hashlib.sha256(frozen.tobytes()).hexdigest()
        assert unique[names[0]][0] == (5 if tick and arm == "Replace" else 1)
        assert unique[names[key["F"][0]]][0] == (6 if tick and not report else 4)


def test_visual_reader_must_match_and_only_select_resident_values_or_base(tmp_path):
    _, frozen = sample(tmp_path)
    path = tmp_path/"Replace"/"selection.npz"
    with np.load(path) as f:
        data = dict(f)
    data["E_route"][1, 3] = 1
    np.savez(path, **data)
    with pytest.raises(AssertionError):
        R.inventory(tmp_path, R.ARMS, [500], frozen)
    data["E_route"][1, 3] = 5
    np.savez(path, **data)
    with pytest.raises(ValueError, match="slot"):
        R.inventory(tmp_path, R.ARMS, [500], frozen)


def test_missing_optimizer_never_removes_a_predictor(tmp_path):
    ids, frozen = sample(tmp_path)
    np.savez(tmp_path/"Parked"/"slow_500.npz", indices=ids, values=np.zeros((2, len(ids)), np.float32))
    with pytest.raises(ValueError, match="four"):
        R.inventory(tmp_path, ["Parked"], [500], frozen)
