"""Task 00418. Open readouts must use one saved post-update mask for every history."""
import hashlib
import json

import numpy as np
import pytest

import salience_eval as S


def digest(x):
    return hashlib.sha256(x).hexdigest()


@pytest.fixture
def bank(tmp_path, monkeypatch):
    """A tiny archive with different masks on each arm, including the outermost bits."""
    weights = np.arange(1, 17, dtype=np.float32)
    monkeypatch.setattr(S, "WIDTH", 16)
    monkeypatch.setattr(S.E, "WIDTH", 16)
    monkeypatch.setattr(S, "K", 3)
    monkeypatch.setattr(S, "SAVES", (0, 2000))
    monkeypatch.setattr(S, "P1", digest(weights))
    for arm, raw in {"Dense": [255, 255], "Top": [129, 1], "Random": [32, 144]}.items():
        folder = tmp_path/arm
        (folder/"weights").mkdir(parents=True)
        (folder/"masks").mkdir()
        packed = np.array(raw, np.uint8)
        np.save(folder/"masks/2000.npy", packed)
        for tick in S.SAVES:
            w = weights + tick//2000
            np.save(folder/"weights"/f"{digest(w)}.npy", w)
            row = dict(weights=digest(w), steps=max(0, tick-31), tick=tick,
                       mask=digest(packed) if tick else None)
            (folder/f"state_{tick}.json").write_text(json.dumps(row))
    return tmp_path


def test_mask_is_latest_packed_selection_and_full_vector_survives(bank):
    for arm in S.ARMS:
        assert set(S.vectors(bank/arm, 0)) == {"Full"}
    assert set(S.vectors(bank/"Dense", 2000)) == {"Full"}
    for arm, indices in (("Top", [0, 7, 15]), ("Random", [2, 8, 11])):
        vectors = S.vectors(bank/arm, 2000)
        full = np.arange(2, 18, dtype=np.float32)
        expected = np.zeros_like(full)
        expected[indices] = full[indices]
        for v in vectors["Full"]:
            np.testing.assert_array_equal(v, full, strict=True)
        for v in vectors["Sparse"]:
            np.testing.assert_array_equal(v, expected, strict=True)
            assert not np.shares_memory(v, vectors["Full"][0])


@pytest.mark.parametrize("arm,raw,rehash", [
    ("Top", [1, 129], False),  # Same cardinality, different bits.
    ("Top", [255, 1], True),
    ("Random", [1, 1], True),
    ("Dense", [255, 254], True),
    ("Top", [224], True),
])
def test_validate_mask_hash_length_and_budget(bank, arm, raw, rehash):
    folder = bank/arm
    packed = np.array(raw, np.uint8)
    np.save(folder/"masks/2000.npy", packed)
    if rehash:
        marker = folder/"state_2000.json"
        state = json.loads(marker.read_text())
        marker.write_text(json.dumps(dict(state, mask=digest(packed))))
    with pytest.raises(ValueError, match="mask|count"):
        S.vectors(folder, 2000)


def test_reject_wrong_clock_premature_selection_and_corrupt_weight(bank):
    folder = bank/"Top"
    path = folder/"state_0.json"
    start = json.loads(path.read_text())
    path.write_text(json.dumps(dict(start, mask="a"*64)))
    with pytest.raises(ValueError, match="premature"):
        S.vectors(folder, 0)
    path = folder/"state_2000.json"
    row = json.loads(path.read_text())
    path.write_text(json.dumps(dict(row, steps=row["steps"]-1)))
    with pytest.raises(ValueError, match="clock"):
        S.vectors(folder, 2000)
    path.write_text(json.dumps(row))
    np.save(folder/"weights"/(row["weights"]+".npy"), np.zeros(16, np.float32))
    with pytest.raises(ValueError, match="parameter"):
        S.vectors(folder, 2000)


def test_follow_uses_completed_markers_only(bank, monkeypatch):
    path = bank/"Random/state_2000.json"
    pending = path.with_suffix(".pending")
    path.rename(pending)
    with pytest.raises(FileNotFoundError):
        list(S.checkpoints(bank, False))
    monkeypatch.setattr(S.time, "sleep", lambda _: pending.rename(path))
    jobs = list(S.checkpoints(bank, True))
    assert len(jobs) == 6
    assert set(jobs) == {(bank/a, t) for a in S.ARMS for t in S.SAVES}
    assert jobs[-1] == (bank/"Random", 2000)


def predict(w):
    return dict(A_pixels=np.full((1, 64, 64), w.sum(), np.uint8),
                A_loss=np.array([w[0]], dtype=np.float32))


def test_no_test_marker_if_second_inference_disagrees(bank, monkeypatch):
    monkeypatch.setattr(S.E, "ROWS", {"A": 1})
    monkeypatch.setattr(S.E, "measure", lambda x, _: {})
    with pytest.raises(ValueError, match="Forecast mismatch"):
        S.run(bank, predict, lambda v: predict(v+1), None, {})
    assert not list(bank.glob("*/test_*.json"))


def test_filenames_modes_and_independent_cpu_recount(bank, monkeypatch):
    monkeypatch.setattr(S.E, "ROWS", {"A": 1})
    monkeypatch.setattr(S.O, "SIZES", {"A": 1})
    monkeypatch.setattr(S.E, "measure", lambda x, _: dict(score=int(x["A"][0, 0, 0])))
    monkeypatch.setattr(S.O, "questions", lambda: (None, {"A": np.zeros((1, 64, 64))}))
    monkeypatch.setattr(S.O, "decode", lambda x, _: int(x["A"].mean()))
    monkeypatch.setattr(S.O, "score", lambda value: dict(score=value))
    S.run(bank, predict, predict, None, {"score": 0})
    assert len(list(bank.glob("*/forecasts/*.npz"))) == 8
    assert not list(bank.glob("*/forecasts/0_Sparse.npz"))
    assert not (bank/"Dense/forecasts/2000_Sparse.npz").exists()
    probes = S.recount(bank)
    assert json.loads((bank/"probes.json").read_text()) == probes
    for arm in S.ARMS:
        assert probes[arm]["0"] == dict(tick=0, Full={"score": 136}, Sparse=None, Copy={"score": 0})
        assert probes[arm]["2000"]["Full"] == {"score": 152}
    assert probes["Dense"]["2000"]["Sparse"] is None
    assert probes["Top"]["2000"]["Sparse"] == {"score": 28}
    assert probes["Random"]["2000"]["Sparse"] == {"score": 27}
    path = bank/"Random/forecasts/2000_Sparse.npz"
    np.savez(path, **predict(np.ones(16, np.float32)))
    with pytest.raises(ValueError, match="Open recount mismatch"):
        S.recount(bank)
