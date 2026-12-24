"""Synthetic curves and miniature archives for task 00430."""
import hashlib
import json

import numpy as np
import pytest

import growthrate_scores as audit

TIMES = (0, 4, 12, 500, 100000, 200000)
COUNTS = dict(Base=(180, 143, 150, 60, 120, 150), Grown=(180, 140, 110, 70, 0, 0),
              Frozen=(180, 160, 144, 145, 144, 144), Tenth=(180, 144, 120, 0, 143, 180),
              Hundredth=(180, 164, 100, 125, 180, 143))


def test_early_delay_and_sustained_are_independent():
    rows = {a: {str(t): {"held": {"hit": n}} for t, n in zip(TIMES, counts, strict=True)}
            for a, counts in COUNTS.items()}
    s = audit.summarize(list(TIMES), rows, {})
    assert s["arms"]["Tenth"]["below80"] == [4, 12]
    assert s["arms"]["Frozen"]["below80"] is None
    assert s["delay"] == dict(Base=False, Grown=False, Frozen=True, Tenth=False, Hundredth=True)
    assert s["sustained"] == {a: a == "Frozen" for a in COUNTS}


@pytest.fixture
def study(monkeypatch, tmp_path):
    parent, growth, out = [tmp_path/k for k in ("parent", "growth", "out")]
    monkeypatch.setattr(audit.prior, "TICKS", TIMES)
    monkeypatch.setitem(audit.prior.WIDTHS, "Grown", 2)
    starts = np.zeros((396, 3), np.int16)
    monkeypatch.setattr(audit, "trials", lambda: (starts, None))
    monkeypatch.setattr(audit, "check_layouts", lambda *_: None)
    monkeypatch.setattr(audit.squares, "render", lambda: None)
    monkeypatch.setattr(audit.squares, "lights", lambda: None)

    def count(data, *_):
        return {"held": {"hit": int((data["hit"][:180, 0] > 0).sum())}}

    monkeypatch.setattr(audit.squares, "recount", count)
    controls, hits = {}, {}
    for arm in audit.ARMS:
        scores = {}
        for i, t in enumerate(TIMES):
            source = arm == "Base" and t != 12
            root = out if arm in audit.NEW else growth
            folder = parent/"Ordinary" if source else root/arm
            tick = t+100000 if source else t
            hit = np.zeros((396, 2), np.int16)
            hit[:COUNTS[arm][i], 0] = 2
            data = dict(starts=starts, hit=hit, squares=np.array([1], np.uint8))
            (folder/"forecasts").mkdir(exist_ok=True, parents=True)
            np.savez(folder/"forecasts"/f"{tick}.npz", **data)
            scores[str(t)] = count(data)
            hits[arm, t] = hit[:180, 0] > 0
            if arm in audit.NEW:
                (folder/"weights").mkdir(exist_ok=True)
                vector = np.array([1, t], np.float32)
                np.save(folder/"weights"/f"{tick}.npy", vector)
                test = dict(tick=tick, sha256=hashlib.sha256(vector).hexdigest(), **count(data))
                (folder/f"test_{tick}.json").write_text(json.dumps(test))
        if arm not in audit.NEW:
            controls[arm] = audit.prior.retention(scores, TIMES)
    pairs = {str(t): audit.prior.paired(hits["Base", t], hits["Grown", t]) for t in TIMES}
    old = dict(number=414, arms=controls, ticks=TIMES, paired=pairs)
    (growth/"summary.json").write_text(json.dumps(old))

    def manifest(folder, _):
        return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in folder.rglob("*") if p.is_file()}

    monkeypatch.setattr(audit, "manifest", manifest)
    return out, parent, growth


def test_full_controls_pairing_is_against_grown(study):
    audit.run(*study)
    result = json.loads((study[0]/"summary.json").read_text())
    assert result["paired"]["Grown"]["4"] == dict(gained=0, lost=0, both=140, neither=40)
    assert result["paired"]["Base"]["4"]["gained"] == 3
    assert result["paired"]["Tenth"]["500"]["lost"] == 70
    assert result["paired"]["Frozen"]["12"]["gained"] == 34


@pytest.mark.parametrize("t", [0, 12, 500, 100000, 200000])
def test_partial_has_no_writes_or_lookahead(study, capsys, t):
    out = study[0]
    for tick in TIMES:
        if tick > t:
            (out/"Tenth"/"forecasts"/f"{tick}.npz").unlink()
    audit.run(*study, partial=t)
    s = json.loads(capsys.readouterr().out)
    assert s["ticks"][-1] == t and not (out/"summary.json").exists()
    assert s["delay"]["Frozen"] is (True if t >= 500 else None)
    assert s["sustained"]["Frozen"] is (True if t >= 200000 else None)


def test_identical_start_checks_more_than_hits(study):
    path = study[0]/"Frozen"/"forecasts"/"0.npz"
    with np.load(path) as f:
        data = dict(f)
    data["squares"][0] += 1
    np.savez(path, **data)
    with pytest.raises(AssertionError):
        audit.run(*study, partial=0)
