"""Task 00419. Strict same-device reproduction and a separate cross-device report."""
import json

import numpy as np
import pytest

import ratecontrol_prefix as P
from test_ratecontrol_eval import archive, bank, digest, predict, reading


@pytest.fixture
def original(archive, monkeypatch):
    out, pilot = archive
    manifest = pilot/"SHA256RESULT"
    lines = manifest.read_text()
    for tick in P.R.PREFIX:
        name = f"Random/state_{tick}.json"
        data = (out/name).read_bytes()
        (pilot/name).write_bytes(data)
        lines += f"{digest(data)}  {name}\n"
    manifest.write_text(lines)
    monkeypatch.setattr(P.R, "PILOT", digest(lines.encode()))
    return out, pilot


def test_exact_reproduction_uses_current_weights_not_saved_output(original):
    out, pilot = original
    (out/"Random/forecasts/0_Full.npz").unlink()
    P.verify(out, pilot, predict, None, reading(0))
    checks = json.loads((out/"verified_prefix.json").read_text())
    assert set(checks) == {"0", "2000"}
    assert checks["0"]["A"] == dict(changed_losses=0, max_abs=0)


def test_exact_reproduction_requires_identical_mse_bits(original):
    out, pilot = original

    def close(w):
        data = predict(w)
        data["A_loss"][0] += 1e-8
        return data

    with pytest.raises(ValueError, match="identical pilot MSE"):
        P.verify(out, pilot, close, None, reading(0))
    assert not (out/"verified_prefix.json").exists()


def test_exact_reproduction_checks_pilot_state(original):
    out, pilot = original
    name = out/"Random/state_2000.json"
    row = json.loads(name.read_text())
    name.write_text(json.dumps(dict(row, mask="b"*64)))
    with pytest.raises(ValueError, match="Different pilot state"):
        P.verify(out, pilot, predict, None, reading(0))


def test_device_differences_are_signed_and_recounted(original):
    out, pilot = original
    model = out/"Random"
    data = predict(P.R.vector(model, 2000))
    data["A_pixels"][0, 0, 0] -= 1
    data["A_pixels"][1, 1, 1] = 255  # Do not wrap when taking a byte difference.
    data["A_loss"][0] -= 1e-5
    np.savez_compressed(model/"forecasts/2000_Full.npz", **data)
    name = model/"test_2000.json"
    row = json.loads(name.read_text())
    row["Full"]["counts"]["A"]["hits"] -= 1
    name.write_text(json.dumps(row))
    P.recount(out, pilot)
    result = json.loads((out/"open_prefix.json").read_text())
    assert result["0"]["A"]["changed_pixels"] == 0
    diff = result["2000"]["A"]
    assert diff["changed_pixels"] == 2 and diff["max_level"] == 255
    assert diff["changed_losses"] == 1 and np.isclose(diff["max_abs"], 1e-5)
    assert diff["scores"]["A"] == dict(hits=-1, points=-100/14336)
    assert json.loads((out/"probes.json").read_text())["Random"]["2000"] == row
    assert json.loads((out/"ages.json").read_text())["Random"]["2000"][0] == 255


def test_report_still_requires_authentic_pilot(original):
    out, pilot = original
    (pilot/"Random/test_0.json").write_text("{}")
    with pytest.raises(ValueError, match="source manifest"):
        P.recount(out, pilot)
    assert not (out/"probes.json").exists()
