"""Small paired glyph exams and synthetic motion controls for tasks 00255–256."""
import json

import numpy as np
import pytest

import cross_discs
import cross_scores as C


def test_matched_targets_include_partial_agreement():
    # Always answering A gets precisely the agreements correct in both histories.
    a = np.tile(np.arange(16), (7, 2, 1))
    d = a.copy()
    d[:, 0, :2] = [1, 0]
    clear = np.ones_like(a, bool)
    d_clear = clear.copy()
    d_clear[0, 1, 3] = False
    row = C.paired((a, clear), (a, d_clear), a, d)
    assert row["all"] == dict(total=224, A=224, D=210, both=210, both_clear=209,
                              frame_total=14, both_frames=7)
    assert row["disagree"] == dict(total=14, A=14, D=0, both=0, both_clear=0)
    assert row["ages"]["0"]["all"]["both_clear"] == 29
    assert row["ages"]["1"]["disagree"]["total"] == 2
    row = C.paired((a, clear), (d, clear), a, d)
    assert row["disagree"]["both"] == 14
    assert row["all"]["both_frames"] == 14


def glyph_hits(n, clear=None):
    return {"plus7": {"external": dict(total=1600, correct=n, clear_correct=n if clear is None else clear)}}


def test_joint_criteria_use_disagreements_only_and_require_clear_acquisition():
    scores = {key: dict(copy=glyph_hits(0), forecast_0=glyph_hits(20, 2), forecast_1=glyph_hits(1120))
              for key in ("A", "D")}

    def row(both):
        return C.checkpoint(scores, 1, dict(all=dict(both=1600, total=1600),
                                           disagree=dict(both=both, total=1000)))

    assert not row(249)["reliable"]
    assert row(250)["reliable"]
    assert not row(599)["strong"]
    assert row(600)["strong"]
    scores["D"]["forecast_1"] = glyph_hits(1119)
    assert not row(600)["strong"]
    scores["D"]["forecast_1"] = glyph_hits(260, 34)
    assert row(250)["reliable"]
    scores["D"]["forecast_1"] = glyph_hits(260, 33)
    assert not row(250)["reliable"]


def test_two_pre_gap_checks_and_retention_boundaries():
    def row(pct):
        return dict(pct=dict(A=85., D=pct), acquired=dict(A=True, D=True),
                    reliable=True, strong=True)
    rows = {str(t): row(p) for t, p in ((959500, 85), (960000, 80), (1008000, 70),
                                       (1200000, 16.25), (1202000, 77.99), (1206000, 78))}
    run = dict(tests=["A", "D"], checkpoints=rows,
               results={"D": dict(copy=glyph_hits(0), forecast_0=glyph_hits(10))})
    decision = C.decision(run)
    assert decision["pre_pct"] == 80 and decision["floor_pct"] == 16.25
    assert decision["away"]["48000"] == dict(pct=70, drop_pp=10, substantial=True, lost=False)
    assert not decision["away"]["240000"]["lost"]
    assert not decision["back"]["2000"]["recovered"]
    assert decision["back"]["6000"]["recovered"]
    rows["1200000"]["pct"]["D"] = 16.24
    assert C.decision(run)["away"]["240000"]["lost"]
    rows["959500"].update(acquired=dict(A=True, D=False), reliable=False, strong=False)
    decision = C.decision(run)
    assert not decision["joint_acquired"] and not decision["reliable"] and not decision["strong"]
    assert not decision["away"]["240000"]["lost"] and not decision["away"]["240000"]["substantial"]
    assert not decision["back"]["6000"]["recovered"]


def small_exam(test):
    turns = (np.arange(7)[:, None]+np.arange(-23, 9))//7
    last = np.array([np.arange(16), np.random.default_rng(7).permutation(16)], np.uint8)
    if test == "A":
        ids = last[:, (np.arange(16)-turns[..., None]) % 16].transpose(1, 0, 2, 3)
    else:
        cycle = np.random.default_rng(255).permutation(16)
        ids = cycle[(np.argsort(cycle)[last][None, :, None]+turns[:, None, :, None]) % 16]
    return dict(history=ids[:, :, :24].astype(np.uint8), future=ids[:, :, 24:].astype(np.uint8))


def test_reject_misaligned_or_leaking_prompt(monkeypatch):
    monkeypatch.setattr(C.S, "STARTS", 2)
    exams = {test: small_exam(test) for test in ("A", "D")}
    monkeypatch.setattr(C.data, "exam", exams.get)
    exams["D"]["history"][0, 0, -1] = np.arange(16)[::-1]
    with pytest.raises(ValueError, match="different grids"):
        C.targets()
    exams["D"] = small_exam("D")
    exams["D"]["history"][3, 1, 4] = exams["D"]["future"][3, 1, 6]
    with pytest.raises(ValueError, match="observed history"):
        C.targets()
    exams["D"] = small_exam("D")
    exams["A"]["future"][2, 0, 4] = exams["A"]["history"][2, 0, -1]
    with pytest.raises(ValueError, match="clock"):
        C.targets()


def archives(folder, other, monkeypatch):
    monkeypatch.setattr(C.S, "STARTS", 2)
    monkeypatch.setattr(C.data, "exam", small_exam)
    for name, tests, saves in (("Solo", [other], C.data.SOLO), ("Run", ["A", other], C.data.MIXED)):
        arm = folder/name
        arm.mkdir()
        (arm/"info.json").write_text(json.dumps(dict(tests=tests, saves=saves)))
        for test in tests:
            if test == "Discs":
                continue
            source = small_exam(test)
            correct = C.data.render(source["future"])
            copy = C.data.render(np.broadcast_to(source["history"][:, :, -1:], source["future"].shape))
            np.savez(arm/f"{test}_optical.npz", pixels=correct)
            for tick in saves:
                pixels = copy if tick == 0 or (test == "D" and tick == 1200000) else correct
                np.savez(arm/f"{test}_forecast_{tick}.npz", pixels=pixels)


def test_glyph_archives_use_phase_and_other_rule_and_are_immutable(tmp_path, monkeypatch):
    archives(tmp_path, "D", monkeypatch)
    report = C.tables(tmp_path)
    assert json.loads((tmp_path/"summary.json").read_text()) == report
    rows = report["Run"]["results"]["D"]
    assert rows["copy"]["plus1"]["external"]["correct"] == 192
    assert rows["copy"]["plus7"]["external"]["correct"] == 0
    assert rows["optical"]["onset"]["external"]["frame_correct"] == 14
    assert rows["forecast_960000"]["paired"]["external"]["gained"] == 224
    other = rows["opposite"]["plus7"]["external"]
    assert 0 < other["correct"] < 224 and other["opposite"] == 224
    pairs = report["Run"]["checkpoints"]["960000"]["pairs"]
    assert pairs["disagree"]["both"] == 224-other["correct"]
    assert report["Solo"]["checkpoints"]["48000"]["acquired"] == {"D": True}
    decision = report["decision"]
    assert decision["strong"] and decision["reliable"] and decision["joint_acquired"]
    assert decision["away"]["240000"]["lost"] and decision["back"]["2000"]["recovered"]
    (tmp_path/"summary.json").write_text("{}")
    with pytest.raises(ValueError, match="Different archived"):
        C.tables(tmp_path)
    assert (tmp_path/"summary.json").read_text() == "{}"


def test_discs_use_food_across_recordings_and_own_baselines(tmp_path, monkeypatch):
    archives(tmp_path, "Discs", monkeypatch)
    monkeypatch.setattr(cross_discs, "ROWS", 4)

    def frames(rate, length=8):
        x = np.zeros((4, length, 64, 64), np.uint8)
        x[:, -1] = rate
        return x

    def score(pixels):
        # Simulate a recording mean that differs from the pooled object fraction.
        return {"food": dict(n=200, hits=199, held=int(pixels[0, -1, 0, 0])/100),
                "poison": dict(held=1.)}

    monkeypatch.setattr(cross_discs, "cases", lambda: (frames(20, 24), frames(100)))
    monkeypatch.setattr(cross_discs, "score", score)
    for name, saves in (("Solo", C.data.SOLO), ("Run", C.data.MIXED)):
        np.savez(tmp_path/name/"Discs_optical.npz", pixels=frames(90))
        for tick in saves:
            rate = {0: 25 if name == "Run" else 10, 48000: 30, 959500: 35, 1008000: 60,
                    1200000: 34, 1202000: 68}.get(tick, 70)
            np.savez(tmp_path/name/f"Discs_forecast_{tick}.npz", pixels=frames(rate))
    report = C.tables(tmp_path)
    assert report["Solo"]["checkpoints"]["48000"]["acquired"] == {"Discs": True}
    assert report["Run"]["results"]["Discs"]["copy"]["food"]["held"] == .2
    assert report["Run"]["results"]["Discs"]["correct"]["food"]["held"] == 1
    assert report["Run"]["results"]["Discs"]["optical"]["food"]["held"] == .9
    assert "pairs" not in report["Run"]["checkpoints"]["960000"]
    d = report["decision"]
    assert d["joint_acquired"] and d["floor_pct"] == 35 and "reliable" not in d
    assert d["away"]["48000"]["substantial"] and d["away"]["240000"]["lost"]
    assert d["back"]["2000"]["recovered"]
    np.savez(tmp_path/"Solo/Discs_optical.npz", pixels=frames(15, 7))
    with pytest.raises(ValueError, match="Invalid pixels"):
        C.tables(tmp_path)
