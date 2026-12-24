"""Miniature archives for the shared prefix, insertion boundary and first-click outcomes."""
import hashlib
import json

import numpy as np
import pytest

import growagain_scores as score

TIMES = (0, 12, 500, 100000, 200000)
HITS = dict(Base=(180, 120, 50, 50, 0), Grown=(180, 100, 40, 20, 0),
            Hundredth=(180, 170, 170, 150, 150), Slow=(180, 144, 160, 144, 143),
            Again=(180, 170, 170, 150, 155))


@pytest.fixture
def study(monkeypatch, tmp_path):
    out, parent, growth, rates = [tmp_path/k for k in ("out", "parent", "growth", "rates")]
    monkeypatch.setattr(score.depth, "TICKS", TIMES)
    monkeypatch.setattr(score, "WIDTHS", {"Slow": 3, "Again": 9})
    monkeypatch.setattr(score, "trials", lambda: (None, None))
    monkeypatch.setattr(score, "check_layouts", lambda *_: None)
    monkeypatch.setattr(score.squares, "render", lambda: None)
    monkeypatch.setattr(score.squares, "lights", lambda: None)

    def tally(data, *_):
        return {"held": {"hit": int((data["hit"][:180, 0] > 0).sum())}}

    monkeypatch.setattr(score.squares, "recount", tally)
    controls, paired = {}, {}
    for arm in score.ARMS:
        rows, paired[arm] = {}, {}
        for t, n, grown in zip(TIMES, HITS[arm], HITS["Grown"], strict=True):
            if arm == "Again" and t < 100000:
                continue
            root = growth if arm in ("Base", "Grown") else rates if arm == "Hundredth" else out
            folder, tick = root/arm, t
            if arm == "Base" and t != 12:
                folder, tick = parent/"Ordinary", t+100000
            (folder/"forecasts").mkdir(parents=True, exist_ok=True)
            mask = np.arange(180) < n
            data = dict(hit=mask[:, None].astype(np.int16), squares=np.array([5], np.uint8))
            np.savez(folder/"forecasts"/f"{tick}.npz", **data)
            rows[str(t)] = tally(data)
            paired[arm][str(t)] = score.depth.paired(np.arange(180) < grown, mask)
            if arm in score.WIDTHS:
                (folder/"weights").mkdir(exist_ok=True)
                weights = np.full(score.WIDTHS[arm], t, np.float32)
                np.save(folder/"weights"/f"{t}.npy", weights)
                test = dict(tick=t, sha256=hashlib.sha256(weights).hexdigest(), **rows[str(t)])
                (folder/f"test_{t}.json").write_text(json.dumps(test))
        if arm in score.CONTROLS:
            controls[arm] = score.depth.retention(rows, TIMES)
    growth_summary = dict(number=414, ticks=TIMES, arms={a: controls[a] for a in ("Base", "Grown")})
    (growth/"summary.json").write_text(json.dumps(growth_summary))
    passed = {a: a == "Hundredth" for a in controls}
    rate_summary = dict(number=415, ticks=TIMES, arms=controls, paired=paired,
                        delay=passed, sustained=passed)
    (rates/"summary.json").write_text(json.dumps(rate_summary))

    def manifest(root, _):
        return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in root.rglob("*") if p.is_file()}

    monkeypatch.setattr(score, "manifest", manifest)
    return out, parent, growth, rates


def test_shared_prefix_and_different_reference_for_delay(study):
    score.run(*study)
    s = json.loads((study[0]/"summary.json").read_text())
    assert s["number"] == 416 and s["ticks"] == list(TIMES)
    assert s["paired"]["Slow"]["12"] == dict(gained=0, lost=26, both=144, neither=10)
    assert s["paired"]["Again"]["200000"]["gained"] == 5
    assert s["delay"]["Slow"] and s["arms"]["Slow"]["below80"] == [100000, 200000]
    assert s["sustained"]["Again"] and not s["sustained"]["Slow"]
    for t in ("0", "12", "500", "100000"):
        assert s["arms"]["Again"]["scores"][t] == s["arms"]["Hundredth"]["scores"][t]


def test_midpoint_read_ends_at_insertion(study, capsys):
    (study[0]/"Again"/"forecasts"/"200000.npz").unlink()
    score.run(*study, partial=100000)
    s = json.loads(capsys.readouterr().out)
    assert s["ticks"][-1] == 100000 and s["sustained"]["Again"] is None
    assert s["paired"]["Again"]["100000"]["both"] == 150
    assert not (study[0]/"summary.json").exists()


@pytest.mark.parametrize("arm,t", [("Slow", 0), ("Again", 100000)])
def test_matching_counts_do_not_hide_changed_forecasts(study, arm, t):
    path = study[0]/arm/"forecasts"/f"{t}.npz"
    with np.load(path) as f:
        data = dict(f)
    data["squares"][0] += 1
    np.savez(path, **data)
    with pytest.raises(AssertionError):
        score.run(*study, partial=100000)


def test_new_score_must_match_saved_weights(study):
    np.save(study[0]/"Again"/"weights"/"100000.npy", np.ones(9, np.float32))
    with pytest.raises(ValueError, match="Different test"):
        score.run(*study, partial=100000)
