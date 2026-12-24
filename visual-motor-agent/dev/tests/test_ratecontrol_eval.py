"""Task 00419. Match both full predictors to open readings and authenticate the pilot."""
import hashlib
import json

import numpy as np
import pytest

import ratecontrol_eval as R


def digest(data):
    return hashlib.sha256(data).hexdigest()


def test_open_schedule():
    assert R.ARMS == ("Random", "Dense")
    assert len(R.SAVES) == 67
    assert len(R.PREFIX) == 32 and R.SAVES[:32] == R.PREFIX
    assert R.SAVES[-12:] == tuple(range(978000, 1000001, 2000))
    assert {t-d for t in (240000, 480000, 720000, 960000)
            for d in (4000, 2000, 0)} <= set(R.SAVES)


@pytest.fixture
def bank(tmp_path, monkeypatch):
    vector = np.arange(1, 17, dtype=np.float32)
    monkeypatch.setattr(R.E, "WIDTH", len(vector))
    monkeypatch.setattr(R, "P1", digest(vector))
    monkeypatch.setattr(R, "PREFIX", (0, 2000))
    monkeypatch.setattr(R, "SAVES", (0, 2000, 1000000))
    for arm in R.ARMS:
        folder = tmp_path/arm
        (folder/"weights").mkdir(parents=True)
        for tick in R.SAVES:
            x = vector + int(tick > 0) + int(tick > 0 and arm == "Dense")
            np.save(folder/"weights"/f"{digest(x)}.npy", x)
            row = dict(tick=tick, weights=digest(x), steps=max(0, tick-31),
                       mask="1"*64 if tick else None)
            (folder/f"state_{tick}.json").write_text(json.dumps(row))
    return tmp_path


def test_full_vector_even_for_random_and_clock_beyond_pilot(bank):
    np.testing.assert_array_equal(R.vector(bank/"Random", 1000000),
                                  np.arange(2, 18, dtype=np.float32), strict=True)
    path = bank/"Dense/state_1000000.json"
    row = json.loads(path.read_text())
    path.write_text(json.dumps(dict(row, steps=row["steps"] % 65536)))
    with pytest.raises(ValueError, match="clock"):
        R.vector(bank/"Dense", 1000000)
    path.write_text(json.dumps(row))
    np.save(bank/"Dense/weights"/(row["weights"]+".npy"), np.zeros(16, np.float32))
    with pytest.raises(ValueError, match="parameter"):
        R.vector(bank/"Dense", 1000000)


def test_follow_skips_unpublished_arm_without_blocking_other(bank, monkeypatch):
    path = bank/"Random/state_2000.json"
    waiting = path.with_suffix(".pending")
    path.rename(waiting)
    with pytest.raises(FileNotFoundError):
        list(R.checkpoints(bank, False))
    monkeypatch.setattr(R.time, "sleep", lambda _: waiting.rename(path))
    order = list(R.checkpoints(bank, True))
    assert len(order) == 6
    assert set(order) == {(bank/arm, t) for arm in R.ARMS for t in R.SAVES}
    assert order[-1] == (bank/"Random", 2000)


def predict(w):
    images = np.zeros((896, 64, 64), np.uint8)
    images[:, 0, 0] = np.arange(896)//128 + int(w[0])
    return {"A_pixels": images, "A_loss": np.ones(896, np.float32)/128}


def reading(hits):
    return {"counts": {"A": {"hits": int(hits), "n": 14336}}}


@pytest.mark.parametrize("key", ["A_pixels", "A_loss"])
def test_store_only_publishes_matching_tests(bank, monkeypatch, key):
    monkeypatch.setattr(R.E, "ROWS", {"A": 896})
    monkeypatch.setattr(R.E, "measure", lambda x, _: reading(x["A"][:, 0, 0].sum()))

    def different(w):
        data = predict(w)
        data[key].flat[-1] += 1
        return data

    with pytest.raises(ValueError, match="Forecast mismatch"):
        R.run(bank, predict, different, None, reading(0))
    assert not list(bank.glob("*/test_*.json"))


@pytest.fixture
def archive(bank, monkeypatch):
    """The fake pilot, like vm-00403, also has scores for a separate sparse inference."""
    monkeypatch.setattr(R.E, "ROWS", {"A": 896})
    monkeypatch.setattr(R.E, "measure", lambda x, _: reading(x["A"][:, 0, 0].sum()))
    monkeypatch.setattr(R.O, "SIZES", {"A": 896})
    monkeypatch.setattr(R.O, "questions", lambda: (None, {"A": np.zeros((896, 1, 1))}))
    monkeypatch.setattr(R.O, "decode", lambda x, _: {"A": x["A"][:, 0, 0].astype(int)})
    monkeypatch.setattr(R.O, "score", lambda x: reading(x["A"].sum()))
    R.run(bank, predict, predict, None, reading(0))
    pilot = bank/"pilot"
    (pilot/"Random/forecasts").mkdir(parents=True)
    for t in R.PREFIX:
        name = f"Random/test_{t}.json"
        row = json.loads((bank/name).read_text())
        (pilot/name).write_text(json.dumps(dict(row, Sparse=reading(101) if t else None)))
        name = f"Random/forecasts/{t}_Full.npz"
        (pilot/name).write_bytes((bank/name).read_bytes())
    files = [p for p in (pilot/"Random").rglob("*") if p.is_file()]
    lines = "".join(f"{digest(p.read_bytes())}  {p.relative_to(pilot)}\n" for p in sorted(files))
    (pilot/"SHA256RESULT").write_text(lines)
    monkeypatch.setattr(R, "PILOT", digest(lines.encode()))
    return bank, pilot


def test_recount_uses_seven_ages_and_only_full_forecasts(archive):
    out, pilot = archive
    assert len(list(out.glob("*/forecasts/*.npz"))) == 6
    probes = R.recount(out, pilot)
    assert json.loads((out/"probes.json").read_text()) == probes
    assert set(probes["Random"]["2000"]) == {"tick", "Full", "Copy"}
    assert probes["Dense"]["1000000"]["Full"] == reading(sum(range(3, 10))*128)
    ages = json.loads((out/"ages.json").read_text())
    assert ages["Random"]["2000"] == [i*128 for i in range(2, 9)]
    checks = json.loads((out/"open_prefix.json").read_text())
    assert set(checks) == {"0", "2000"}
    assert checks["0"]["A"]["changed_losses"] == 0
    (out/"Random/forecasts/0_Sparse.npz").touch()
    with pytest.raises(ValueError, match="forecast files"):
        R.recount(out, pilot)


@pytest.mark.parametrize("path", ["SHA256RESULT", "Random/test_2000.json",
                                  "Random/forecasts/0_Full.npz"])
def test_pilot_requires_authentication(archive, path):
    out, pilot = archive
    with (pilot/path).open("ab") as f:
        f.write(b" ")
    with pytest.raises(ValueError, match="manifest|pilot file"):
        R.recount(out, pilot)
    assert not (out/"probes.json").exists()


def test_recount_detects_late_score_change(archive):
    out, pilot = archive
    path = out/"Dense/test_1000000.json"
    row = json.loads(path.read_text())
    path.write_text(json.dumps(dict(row, Full=reading(123))))
    with pytest.raises(ValueError, match="Open recount mismatch"):
        R.recount(out, pilot)


def test_prefix_detects_changed_pixel_even_when_score_does_not_change(archive):
    out, pilot = archive
    path = out/"Random/forecasts/2000_Full.npz"
    data = predict(R.vector(out/"Random", 2000))
    data["A_pixels"][0, 1, 1] = 1
    np.savez_compressed(path, **data)
    with pytest.raises(ValueError, match="pilot pixels"):
        R.recount(out, pilot)


@pytest.mark.parametrize("error", [1e-8, 1e-4])
def test_prefix_counts_tiny_mse_changes_and_rejects_large_ones(archive, error):
    out, pilot = archive
    path = out/"Random/forecasts/0_Full.npz"
    data = predict(R.vector(out/"Random", 0))
    data["A_loss"][2] += error
    np.savez_compressed(path, **data)
    if error > 1e-7:
        with pytest.raises(ValueError, match="pilot loss difference"):
            R.recount(out, pilot)
    else:
        R.recount(out, pilot)
        check = json.loads((out/"open_prefix.json").read_text())["0"]["A"]
        assert check["changed_losses"] == 1 and 0 < check["max_abs"] < 1e-7
