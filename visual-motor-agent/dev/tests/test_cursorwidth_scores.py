"""Synthetic cursor counts, paired identities and tiny saved forecasts."""
import hashlib
import json

import numpy as np
import pytest

import cursorwidth_scores as score


def test_parameter_counts_exclude_vision():
    assert [score.parameters(w) for w in score.WIDTHS] == [
        2699200, 686080, 177184, 47152, 13240, 2152]


def test_first_crossing_final_retention_and_strict_failure():
    def classify(first, middle, last):
        ticks = [50000, 75000, 100000]
        rows = {str(t): {"held": {"hit": n}} for t, n in zip(ticks, (first, middle, last))}
        return score.summarize(12, ticks, rows)

    rebound = classify(144, 143, 144)
    assert rebound["first80"] == 50000 and rebound["strong"] and not rebound["sustained"]
    drop = classify(0, 144, 143)
    assert drop["first80"] == 75000 and not drop["strong"] and not drop["sustained"]
    assert classify(17, 144, 144)["sustained"]
    assert classify(17, 17, 17)["failed"]
    assert not classify(18, 8, 1)["failed"]
    assert not classify(1, 18, 1)["failed"]
    assert not classify(0, 0, 18)["failed"]


@pytest.fixture
def samples(tmp_path, monkeypatch):
    # All arms produce the same pixels initially despite distinct predictor shapes.
    monkeypatch.setattr(score, "inputs", lambda parent: ())
    monkeypatch.setattr(score, "parameters", lambda width: width*2)

    def count(data, *_):
        return {"held": {"hit": int((data["hit"][:180, 0] > 0).sum())}}

    monkeypatch.setattr(score.squares, "recount", count)
    for width in score.WIDTHS:
        root = tmp_path/f"W{width}"
        for name in ("forecasts", "weights"):
            (root/name).mkdir(parents=True)
        for t in score.TICKS:
            weights = np.full(width*2, t, np.float32)
            np.save(root/"weights"/f"{t}.npy", weights)
            state = dict(tick=t, sha256=hashlib.sha256(weights).hexdigest())
            (root/f"state_{t}.json").write_text(json.dumps(state))
            hit = np.zeros((396, 2), np.int16)
            if t >= 500:
                hit[:150 if width == 192 else 120, 0] = 1
                if width == 4:
                    hit[170:175, 0] = 2
            data = dict(hit=hit, squares=np.array([0], np.uint8))
            np.savez(root/"forecasts"/f"{t}.npz", **data)
            (root/f"test_{t}.json").write_text(json.dumps(dict(**state, **count(data))))
    return tmp_path


def test_full_and_partial_comparisons(samples, capsys):
    score.run(samples, samples, 500)
    early = json.loads(capsys.readouterr().out)
    assert early["ticks"] == [0, 500] and not (samples/"summary.json").exists()
    assert early["arms"]["W192"]["first80"] == 500
    assert all(early["arms"]["W4"][key] is None for key in ("strong", "sustained", "failed"))
    score.run(samples, samples)
    result = json.loads((samples/"summary.json").read_text())
    assert result["number"] == 417 and len(result["arms"]) == 6
    assert result["paired"]["W4"]["500"] == dict(gained=5, lost=30, both=120, neither=25)
    assert result["paired"]["W192"]["500"] == dict(gained=0, lost=0, both=150, neither=30)
    assert result["arms"]["W192"]["sustained"] and not result["arms"]["W4"]["strong"]


def test_zero_step_pixels_must_match(samples):
    path = samples/"W12"/"forecasts"/"0.npz"
    with np.load(path) as f:
        data = dict(f)
    data["squares"][0] += 1
    np.savez(path, **data)
    with pytest.raises(AssertionError):
        score.run(samples, samples, 0)


def test_weight_digest_and_evaluation_record(samples):
    folder = samples/"W4"
    np.save(folder/"weights"/"500.npy", np.zeros(8, np.float32))
    with pytest.raises(ValueError, match="predictor"):
        score.replay(folder, 4, 500, ())
    (folder/"test_0.json").write_text("{}")
    with pytest.raises(ValueError, match="test"):
        score.replay(folder, 4, 0, ())
