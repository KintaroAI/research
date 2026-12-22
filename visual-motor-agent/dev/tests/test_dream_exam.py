"""CPU tests for the separate evaluator and its one-bit confirmation decision."""
import hashlib
import json

import numpy as np
import pytest
import torch

import dream_exam as D


def row(passes):
    pairs = dict(all=dict(total=14336, A=10000, D=12000),
                 disagree=dict(total=13349, both=8010 if passes else 8009))
    food = dict(hits=922, n=2048)
    return dict(pairs=pairs, Discs=dict(food=food), pct=D.S.percentages(pairs, food))


def saves(out, extended=False):
    times = [*D.S.SAVES, 48000] if extended else list(D.S.SAVES)
    (out/"Run"/"info.json").write_text(json.dumps(dict(saves=times)))


def trial(tmp_path, monkeypatch, passing):
    out = tmp_path/"out"
    (out/"Run").mkdir(parents=True)
    saves(out)
    baseline = tmp_path/"vm261"
    baseline.mkdir()
    frozen = {str(t): row(t >= 24000) for t in (*D.S.SAVES, 48000)}
    (baseline/"summary.json").write_text(json.dumps(dict(rows=frozen)))
    recorded = []

    def record(folder, vision, ref, times):
        assert folder == out/"Run" and ref == baseline
        recorded.append(tuple(times))
        for t in times:
            (folder/f"{t}.npz").touch()

    def score(path, targets):
        assert path.is_file()
        return row(int(path.stem) in passing)

    monkeypatch.setattr(D, "record", record)
    monkeypatch.setattr(D.S, "score", score)
    return (out, tmp_path/"vision", baseline), recorded


def test_stop_at_24k_and_compare_all_common_times(tmp_path, monkeypatch):
    args, calls = trial(tmp_path, monkeypatch, set())
    report = D.evaluate(*args)
    out = args[0]
    assert not (out/"confirm.flag").exists()
    assert report == json.loads((out/"summary.json").read_text())
    assert report["first_pass"] is None and not report["confirmed"]
    assert list(report["rows"]) == list(report["baseline"]) == [str(t) for t in D.S.SAVES]
    assert report["baseline"]["6000"] == row(False)["pct"]
    assert report["baseline"]["24000"] == row(True)["pct"]
    assert calls == [D.S.SAVES] and not (out/"Run"/"48000.npz").exists()
    assert D.evaluate(*args) == report


@pytest.mark.parametrize("passing, first, confirmed", [
    ({500, 48000}, 500, False),
    ({24000}, 24000, False),
    ({3000, 24000, 48000}, 3000, True),
    ({24000, 48000}, 24000, True),
])
def test_extension_only_records_48k_then_scores_all(tmp_path, monkeypatch, passing, first, confirmed):
    args, calls = trial(tmp_path, monkeypatch, passing)
    out = args[0]
    assert D.evaluate(*args) is None
    assert (out/"confirm.flag").read_bytes() == b""
    assert not (out/"summary.json").exists()
    saves(out, True)
    report = D.evaluate(*args, extend=True)
    assert calls == [D.S.SAVES, (48000,)]
    assert report["first_pass"] == first and report["confirmed"] is confirmed
    assert report["rows"]["48000"] == row(48000 in passing)
    assert report["baseline"]["48000"] == row(True)["pct"]
    assert D.evaluate(*args, extend=True) == json.loads((out/"summary.json").read_text()) == report


def test_reject_inconsistent_phase_or_changed_initial_readings(tmp_path, monkeypatch):
    passing = {24000}
    args, calls = trial(tmp_path, monkeypatch, passing)
    out = args[0]
    with pytest.raises(ValueError, match="phase"):
        D.evaluate(*args, extend=True)
    D.evaluate(*args)
    saves(out, True)
    passing.clear()
    with pytest.raises(ValueError, match="conflicts"):
        D.evaluate(*args, extend=True)
    assert calls == [D.S.SAVES]
    (out/"confirm.flag").unlink()
    with pytest.raises(ValueError, match="Missing"):
        D.evaluate(*args, extend=True)
    saves(out)
    passing.add(0)
    with pytest.raises(ValueError, match="starting"):
        D.evaluate(*args)
    assert not (out/"summary.json").exists()


def test_checkpoint_clocks_digests_and_fork(tmp_path, monkeypatch):
    base = tmp_path/"baseline"
    (base/"Run").mkdir(parents=True)
    hashes = np.arange(96*32).reshape(96, 32).astype(np.uint8)
    np.savez(base/"Run"/"training.npz", sha256=hashes)
    start = dict(weights=torch.ones(3), moments=torch.zeros(2, 3), updates=900480,
                 input_sha256=hashlib.sha256(b"").hexdigest())
    values = {k: x.clone() if torch.is_tensor(x) else x for k, x in start.items()}
    monkeypatch.setattr(D.T, "checkpoint",
                        lambda path, tick, mode: start if path == base/"Run" else values)
    assert torch.equal(D.weights(tmp_path, base, 0), start["weights"])
    values["moments"][0, 1] = 1.
    with pytest.raises(AssertionError):
        D.weights(tmp_path, base, 0)
    values.update(updates=900480+28140, input_sha256=hashlib.sha256(hashes[:48]).hexdigest())
    assert torch.equal(D.weights(tmp_path, base, 24000), values["weights"])
    values["updates"] -= 1
    with pytest.raises(ValueError, match="optimizer"):
        D.weights(tmp_path, base, 24000)
    values["updates"] += 1
    values["input_sha256"] = hashlib.sha256(hashes).hexdigest()
    with pytest.raises(ValueError, match="input stream"):
        D.weights(tmp_path, base, 24000)


def test_record_checks_fork_and_existing_pixels(tmp_path, monkeypatch):
    base = tmp_path/"baseline"
    (base/"Run").mkdir(parents=True)
    np.savez(base/"Run"/"0.npz", A=np.zeros(2, np.uint8))
    monkeypatch.setattr(D.T, "initial", lambda path, device: (0, 1))
    monkeypatch.setattr(D.J, "histories", lambda codec: 123)
    monkeypatch.setattr(D.J, "forecast",
                        lambda codec, predictor, w, codes: dict(A=np.full(2, int(w.item()), np.uint8)))
    monkeypatch.setattr(D, "weights", lambda folder, baseline, tick: torch.tensor(tick//500))
    args = tmp_path, tmp_path/"vision", base, (0, 500)
    D.record(*args, device="cpu")
    D.record(*args, device="cpu")
    with np.load(tmp_path/"500.npz") as f:
        np.testing.assert_array_equal(f["A"], np.ones(2, np.uint8))
    np.savez(tmp_path/"500.npz", A=np.zeros(2, np.uint8))
    with pytest.raises(AssertionError):
        D.record(*args, device="cpu")
    np.savez(base/"Run"/"0.npz", A=np.ones(2, np.uint8))
    with pytest.raises(AssertionError):
        D.record(*args, device="cpu")
