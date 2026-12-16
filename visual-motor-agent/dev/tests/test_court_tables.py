"""Check the ball denominator, separate paddle and paired six-checkpoint decision."""
import json
import sys

import numpy as np
import pytest

import court_eval as E
import court_tables as T
import wm_measures as W


def reading(n=4):
    shape = (2, n, len(T.TICKS))
    a = dict(kinds=np.array(E.KINDS), ticks=T.TICKS, truth=np.zeros((*shape, 2)),
             sq=np.full(shape[1:], 4 * 4096), zero_sq=np.full(shape[1:], 9 * 4096),
             unique=np.array(n), spread=np.array(0.5))
    a["dist"] = np.zeros(shape)
    a["dist"][0, 0] = np.nan
    a["available"] = np.isfinite(a["dist"])
    a["found"] = a["available"].copy()
    a["zero_dist"], a["zero_found"] = a["dist"].copy(), a["found"].copy()
    a["line_dist"] = a["dist"].copy()
    a["line_dist"][0, 1] = np.nan
    return a


def test_exclude_unavailable_and_keep_missed():
    a = reading()
    a["dist"][0, 1:] = np.array([2, 3, 0])[:, None]
    a["found"][:, 3] = False
    a["zero_found"][0, 1:] = False
    a["line_dist"][0, 2] = 3
    r = T.measure(a)
    for key, value in dict(ball=1/3, lost=1/3, paddle=.75, second_lost=.25, n=3, line_n=2,
                           line=.5, line_paddle=1., still=0., still_paddle=1., rmse=2., still_rmse=3.).items():
        np.testing.assert_array_equal(r[key], np.full(5, value))
    a["found"][0, 0] = True
    with pytest.raises(ValueError, match="position"):
        T.measure(a)
    a["found"][0, 0] = False
    a["line_dist"][0, 0] = 0.
    with pytest.raises(ValueError, match="straight-line"):
        T.measure(a)


def test_paired_omissions_and_same_three_exams():
    data = {arm: dict(ball=np.zeros((4, 2, 12, 5))) for arm in ("A", "B")}
    data["B"]["ball"][:, :, :6] = 1.
    a = data["A"]["ball"]
    a[:3, :, -1, 0] = .19
    a[:3, 0, -6:, 1] = .15
    a[1:, 1, -6:, 1] = .15
    decisions = T.decisions(data, ["A:B", "B:A"])
    assert len(decisions) == 4
    assert decisions["A minus B ball +8"]["verdict"] == "ahead"
    assert decisions["A minus B ball +8"]["omissions"] == ["ahead"] * 5 + ["unresolved"]
    assert decisions["B minus A ball +8"]["verdict"] == "behind"
    assert decisions["A minus B ball +16"]["verdict"] == "unresolved"
    with pytest.raises(ValueError, match="comparison"):
        T.decisions(data, ["A:A"])


def test_historical_arm_summary_and_integrity(tmp_path, monkeypatch, capsys):
    out, archive = tmp_path / "new", tmp_path / "old"
    steps = E.STEPS
    a = reading(256)
    a.update(e=np.repeat(np.arange(W.COPIES), len(W.STARTS)), s=np.tile(W.STARTS, W.COPIES))
    for arm, root in (("Eight", archive), ("TwoFirst", out)):
        a["found"][0, 1:32] = arm == "TwoFirst"
        values = T.measure(a)
        for name, seed in E.EXAMS.items():
            for j in (1, 2):
                for step in steps:
                    label = f"{arm}_s{j}"
                    run = label.replace("TwoFirst", "Two")
                    meta = dict(domain="court", life=label, seed=seed, training_seed=j, step=step, exam=name,
                                frames=E.MARKS[name], run=run, passes=1, module="test", model={}, starts=256,
                                ticks=E.TICKS, held={k: values[k] for k in E.KINDS}, next=dict(skill=.1))
                    path = root / "exams" / name / f"{label}_{step}"
                    E.save(path, a, meta)
    monkeypatch.setattr(sys, "argv", ["court_tables.py", "--out", str(out), "--arms", f"Eight={archive}",
                                      "TwoFirst", "--compare", "TwoFirst:Eight", "--steps", *map(str, steps)])
    T.main()
    text = capsys.readouterr().out
    assert "| TwoFirst minus Eight | +16 | +12.2 | +12.2 | ahead | 6/6 |" in text
    assert "| 3003 | Forecast | 255 |" in text and "| 3003 | Straight line | 254 |" in text
    with np.load(out / "court.npz") as f:
        assert f["TwoFirst_ball"].shape == (4, 2, 6, 5)
        assert f["Eight_unique"].shape == (4, 2, 6)
        assert np.all(f["Eight_n"] == 255) and np.all(f["TwoFirst_line_n"] == 254)
    d = json.loads((out / "decisions.json").read_text())
    assert d["TwoFirst minus Eight ball +8"]["verdict"] == "ahead"
    path.with_suffix(".npz").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="damaged"):
        T.main()
