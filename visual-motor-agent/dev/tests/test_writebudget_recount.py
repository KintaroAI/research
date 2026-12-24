"""Task 00420. Check the open scores, control authentication and common starting output."""
import hashlib
import json

import numpy as np
import pytest

import writebudget_recount as W


def sign(control, monkeypatch):
    lines = []
    for path in sorted(control.rglob("*")):
        if path.is_file() and path.name != "SHA256RESULT":
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            lines.append(f"{digest}  {path.relative_to(control)}\n")
    manifest = "".join(lines).encode()
    (control/"SHA256RESULT").write_bytes(manifest)
    monkeypatch.setattr(W, "CONTROL", hashlib.sha256(manifest).hexdigest())


def arrays(level):
    images = np.zeros((896, 64, 64), np.uint8)
    images[:, 0, 0] = np.arange(896)//128 + level
    data = {"A_pixels": images, "A_loss": np.full(896, 0.01, np.float32)}
    for name in ("Discs", "Breakout"):
        data[name+"_pixels"] = np.full((1, 64, 64), level, np.uint8)
        data[name+"_loss"] = np.zeros(1, np.float32)
    return data


def decode(images, _):
    scores = {"A": images["A"][:, 0, 0].astype(int)}
    for kind, world in W.O.OBJECTS.items():
        n = {"ball": 1005, "paddle": 1024}.get(kind, 2048)
        scores[kind] = np.array([[n, int(images[world][0, 0, 0]), 5]])
    return scores


def expected(level):
    counts = {"A": {"n": 14336, "hits": (3+level)*896}}
    for name, n in (("food", 2048), ("poison", 2048), ("ball", 1005), ("paddle", 1024)):
        counts[name] = dict(n=n, hits=level, misses=5)
    return dict(counts=counts, pct={k: 100*v["hits"]/v["n"] for k, v in counts.items()})


@pytest.fixture
def bank(tmp_path, monkeypatch):
    monkeypatch.setattr(W, "SAVES", (0, 1000000))
    monkeypatch.setattr(W.O, "SIZES", dict(A=896, Discs=1, Breakout=1))
    last = {w: arrays(0)[w+"_pixels"] for w in W.O.SIZES}
    monkeypatch.setattr(W.O, "questions", lambda: (None, last))
    monkeypatch.setattr(W.O, "decode", decode)
    out, control = tmp_path/"new", tmp_path/"control"
    probes, ages = {}, {}
    for arm, final in (("Random", 2), ("Thirty", 3), ("Dense", 4)):
        folder = (out if arm == "Thirty" else control)/arm
        (folder/"forecasts").mkdir(parents=True)
        probes[arm], ages[arm] = {}, {}
        for t, level in ((0, 1), (1000000, final)):
            np.savez_compressed(folder/"forecasts"/f"{t}_Full.npz", **arrays(level))
            row = dict(tick=t, Full=expected(level), Copy=expected(0))
            (folder/f"test_{t}.json").write_text(json.dumps(row))
            probes[arm][str(t)] = row
            ages[arm][str(t)] = [(level+i)*128 for i in range(7)]
    for name, data in (("probes", probes), ("ages", ages)):
        saved = {arm: data[arm] for arm in ("Random", "Dense")}
        (control/f"{name}.json").write_text(json.dumps(saved))
    sign(control, monkeypatch)
    return out, control, probes, ages


def test_joint_open_outputs_match_each_arm(bank):
    out, control, probes, ages = bank
    assert W.recount(out, control) == probes
    rows = json.loads((out/"probes.json").read_text())
    assert list(rows) == ["Random", "Thirty", "Dense"]
    assert rows == probes
    assert json.loads((out/"ages.json").read_text()) == ages
    assert set(json.loads((control/"probes.json").read_text())) == {"Random", "Dense"}


@pytest.mark.parametrize("name", ["SHA256RESULT", "Random/test_0.json",
                                  "Dense/forecasts/1000000_Full.npz", "probes.json", "ages.json"])
def test_corrupt_control_file_is_rejected_even_if_counts_match(bank, name):
    out, control, *_ = bank
    with (control/name).open("ab") as f:
        f.write(b" ")
    with pytest.raises(ValueError, match="manifest"):
        W.recount(out, control)
    assert not (out/"probes.json").exists()
    assert not (out/"ages.json").exists()


@pytest.mark.parametrize("name", ["ages", "probes"])
def test_compare_archived_aggregate_and_age_breakdown(bank, name, monkeypatch):
    out, control, *_ = bank
    path = control/f"{name}.json"
    saved = json.loads(path.read_text())
    row = saved["Dense"]["1000000"]
    if name == "ages":
        row[1], row[0] = row[0], row[1]  # Same total, different phases.
    else:
        row["Full"]["counts"]["paddle"]["misses"] -= 1
    path.write_text(json.dumps(saved))
    sign(control, monkeypatch)
    with pytest.raises(ValueError, match="Changed control"):
        W.recount(out, control)


@pytest.mark.parametrize("arm", ["Dense", "Thirty"])
@pytest.mark.parametrize("key", ["Breakout_loss", "Discs_pixels"])
def test_initial_arrays_must_be_bitwise_identical(bank, arm, key, monkeypatch):
    out, control, *_ = bank
    folder = (out if arm == "Thirty" else control)/arm
    data = arrays(1)
    if key == "Breakout_loss":
        data[key][0] = -0.0
    else:
        data[key][0, 1, 1] += 1  # Outside the fake reader's scoring region.
    np.savez_compressed(folder/"forecasts/0_Full.npz", **data)
    sign(control, monkeypatch)
    with pytest.raises(ValueError, match="initial pixels or MSE"):
        W.recount(out, control)


@pytest.mark.parametrize("arm", ["Random", "Thirty", "Dense"])
def test_redecode_each_arm_from_pixels(bank, arm, monkeypatch):
    out, control, *_ = bank
    folder = (out if arm == "Thirty" else control)/arm
    np.savez_compressed(folder/"forecasts/1000000_Full.npz", **arrays(5))
    sign(control, monkeypatch)
    with pytest.raises(ValueError, match=f"Open recount mismatch for {arm}"):
        W.recount(out, control)


def test_only_expected_saves_and_modes(bank):
    out, control, *_ = bank
    (out/"Thirty/forecasts/1000000_Sparse.npz").touch()
    with pytest.raises(ValueError, match="forecast files"):
        W.recount(out, control)
