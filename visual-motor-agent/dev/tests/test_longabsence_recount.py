"""Task 00421. Check each series, the common start and the seven letter timings."""
import json

import numpy as np
import pytest

import longabsence_recount as L
from test_writebudget_recount import arrays, decode, expected


def test_sampling_around_switches():
    assert L.ARMS == ("Ordinary", "Slow", "Random", "Thirty")
    usual = (500, 2000, 10000, 25000, 50000, 75000, 100000)
    later = sorted((*usual, 32, 100, 1000, 4000))
    assert tuple(L.SAVES) == (0, *usual, *(t+d for t in (100000, 200000, 300000) for d in later))


@pytest.fixture
def predictions(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "SAVES", (0, 300000, 300032))
    monkeypatch.setattr(L.O, "SIZES", dict(A=896, Discs=1, Breakout=1))
    copied = {w: arrays(0)[w+"_pixels"] for w in L.O.SIZES}
    monkeypatch.setattr(L.O, "questions", lambda: (None, copied))
    monkeypatch.setattr(L.O, "decode", decode)
    probes, ages = {}, {}
    for i, arm in enumerate(L.ARMS):
        folder = tmp_path/arm
        (folder/"forecasts").mkdir(parents=True)
        probes[arm], ages[arm] = {}, {}
        for t, level in zip(L.SAVES, (1, i+2, i+6), strict=True):
            np.savez_compressed(folder/"forecasts"/f"{t}_Full.npz", **arrays(level))
            row = dict(tick=t, Full=expected(level), Copy=expected(0))
            (folder/f"test_{t}.json").write_text(json.dumps(row))
            probes[arm][str(t)] = row
            ages[arm][str(t)] = [(level+j)*128 for j in range(7)]
    return tmp_path, probes, ages


def test_all_arms_and_ages_at_return(predictions):
    out, probes, ages = predictions
    assert L.recount(out) == probes
    assert json.loads((out/"probes.json").read_text()) == probes
    assert json.loads((out/"ages.json").read_text()) == ages


@pytest.mark.parametrize("key", ["Discs_pixels", "Breakout_loss"])
def test_start_requires_all_identical_bits(predictions, key):
    out, *_ = predictions
    data = arrays(1)
    if key == "Discs_pixels":
        data[key][0, 42, 42] += 1  # Outside the scoring region of this fake reader.
    else:
        data[key][0] = -0.0
    np.savez_compressed(out/"Thirty/forecasts/0_Full.npz", **data)
    with pytest.raises(ValueError, match="Different initial forecasts"):
        L.recount(out)
    assert not (out/"ages.json").exists() and not (out/"probes.json").exists()


@pytest.mark.parametrize("arm", ["Ordinary", "Slow", "Random", "Thirty"])
def test_recount_decodes_every_arm(predictions, arm):
    out, *_ = predictions
    np.savez_compressed(out/arm/"forecasts/300000_Full.npz", **arrays(0))
    with pytest.raises(ValueError, match=f"Open recount mismatch for {arm} at 300000"):
        L.recount(out)


@pytest.mark.parametrize("mode", ["Full", "Copy"])
def test_independent_ball_miss_count(predictions, mode):
    out, *_ = predictions
    path = out/"Slow/test_300032.json"
    row = json.loads(path.read_text())
    row[mode]["counts"]["ball"]["misses"] += 1
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="Open recount mismatch for Slow at 300032"):
        L.recount(out)


def test_arm_inventories_are_exact(predictions):
    out, *_ = predictions
    extra = out/"Ordinary/forecasts/300032_Sparse.npz"
    extra.touch()
    with pytest.raises(ValueError, match="forecast files"):
        L.recount(out)
    extra.unlink()
    (out/"Random/test_300032.json").unlink()
    with pytest.raises(ValueError, match="test files"):
        L.recount(out)
