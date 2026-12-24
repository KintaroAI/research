"""Synthetic first-click outcomes for the depth comparison."""
import json

import numpy as np
import pytest

import deepgrowth_scores as audit


def curve(ticks, hits):
    rows = {str(t): {"held": {"hit": n}} for t, n in zip(ticks, hits, strict=True)}
    return audit.retention(rows, ticks)


def test_first_strict_drop_rebound_and_irregular_average():
    ticks = [0, 4, 8, 16, 64, 128, 500, 10000, 100000]
    hits = [180, 144, 143, 180, 90, 89, 100, 0, 0]
    arm = curve(ticks, hits)
    assert arm["below80"] == [4, 8] and arm["below50"] == [64, 128]
    interpolated = np.interp(np.arange(500)+.5, ticks, hits)
    assert arm["average"] == pytest.approx(interpolated.mean()/180*100)
    assert curve([0], [180])["average"] == 100.


def test_decision_requires_both_later_drop_and_higher_average():
    ticks = [0, 8, 16, 500, 10000]
    base = curve(ticks, [180, 100, 120, 120, 0])
    assert audit.promising(base, curve(ticks, [180, 150, 120, 120, 0]))
    assert not audit.promising(base, curve(ticks, [180, 150, 0, 0, 0]))
    assert not audit.promising(base, curve(ticks, [180, 140, 180, 180, 0]))
    never = curve(ticks, [180]*5)
    assert never["below80"] is None and never["below50"] is None
    assert audit.promising(base, never) and not audit.promising(never, never)


def test_paired_counts_and_zero_step_forecast_identity():
    a = np.arange(180) < 80
    b = (np.arange(180) >= 20) & (np.arange(180) < 115)
    assert audit.paired(a, b) == dict(gained=35, lost=20, both=60, neither=65)
    old = dict(squares=np.array([3, 7], np.uint8), hit=a)
    new = {k: v.copy() for k, v in old.items()}
    audit.identical(old, new)
    new["squares"][1] = 8
    with pytest.raises(AssertionError):
        audit.identical(old, new)


def test_partial_reads_only_requested_ticks_and_prints_json(monkeypatch, capsys, tmp_path):
    seen = []

    def stub(out, parent, files, arm, tick, inputs):
        seen.append((arm, tick))
        count = 180 if not tick or arm == "Grown" else 132
        return {"held": {"hit": count}}, {"hit": (np.arange(180) < count)[:, None]}

    monkeypatch.setattr(audit, "manifest", lambda *_: {})
    monkeypatch.setattr(audit, "trials", lambda: (None, None))
    monkeypatch.setattr(audit, "check_layouts", lambda *_: None)
    monkeypatch.setattr(audit.squares, "render", lambda: None)
    monkeypatch.setattr(audit.squares, "lights", lambda: None)
    monkeypatch.setattr(audit, "read", stub)
    audit.run(tmp_path, tmp_path, partial=2)
    result = json.loads(capsys.readouterr().out)
    assert result["ticks"] == [0, 1, 2]
    assert seen == [(arm, t) for t in result["ticks"] for arm in ("Base", "Grown")]
    assert result["arms"]["Base"]["below80"] == [0, 1]
    assert result["arms"]["Base"]["average"] == 80.
    assert result["paired"]["2"]["gained"] == 48 and result["promising"] is None
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("arm,t,local,source_tick", [
    ("Base", 0, False, 100000), ("Base", 200000, False, 300000),
    ("Base", 20, True, 20), ("Grown", 0, True, 0),
])
def test_weight_and_test_provenance(arm, t, local, source_tick, tmp_path, monkeypatch):
    out, parent = tmp_path/"out", tmp_path/"parent"
    folder = out/arm if local else parent/"Ordinary"
    for kind in ("weights", "forecasts"):
        (folder/kind).mkdir(parents=True)
    weights = np.arange(5, dtype=np.float32)
    monkeypatch.setitem(audit.WIDTHS, arm, len(weights))
    raw = folder/"weights"/f"{source_tick}.npy"
    np.save(raw, weights)
    np.savez(folder/"forecasts"/f"{source_tick}.npz", hit=np.array([1]))
    scores = {"held": {"hit": 1}}
    record = dict(tick=source_tick, sha256=audit.hashlib.sha256(weights).hexdigest(), **scores)
    (folder/f"test_{source_tick}.json").write_text(json.dumps(record))
    files = {str(p.relative_to(parent)): audit.hashlib.sha256(p.read_bytes()).hexdigest()
             for p in parent.rglob("*") if p.is_file()}
    monkeypatch.setattr(audit.squares, "recount", lambda data: {"held": {"hit": int(data["hit"][0])}})
    assert audit.read(out, parent, files, arm, t, ())[0] == scores
    np.save(raw, weights+1)
    with pytest.raises(ValueError):
        audit.read(out, parent, files, arm, t, ())
