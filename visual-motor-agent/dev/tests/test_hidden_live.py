"""The live forecast is the one made before seeing the current page."""
import json

import numpy as np
import pytest
import torch

import hidden_live as L


def ideal(schedule):
    """A perfect controller apart from four triggers and hidden switch costs."""
    n = schedule[-1]["stop"]
    y = np.broadcast_to((np.arange(n, dtype=np.uint8) % 2)[:, None], (n, 16))
    traces, predictions = {}, {}
    for arm in L.ARMS:
        t = {k:np.full(n, -1, np.int8) for k in L.CHOICES}
        t["probe"] = np.zeros(n, bool)
        t["loss"] = np.zeros(n, np.float32)
        for v in L.layout(schedule, n):
            a, b, k, correct = v["start"], v["stop"], v["kind"], v["expected"]
            t["learnslot"][a:b] = correct
            if k in ("N", "S") and v["initial"]:
                t["event"][a+3] = t["after"][a+3] = correct
                a += 4
            t["route"][a:b] = t["after"][a:b] = correct
            t["match"][a:b] = correct
            if arm == "Hidden" and v["change"] and not v["initial"]:
                t["route"][a] = -1 if k == "N" else 0
                t["probe"][a] = True
            if arm == "Hidden" and k == "R" and not v["initial"]:
                t["match"][a:b] = 0
        traces[arm] = t
        p = y.copy()
        p[t["route"] != t["learnslot"]] ^= 1
        predictions[arm] = p
    return traces, y, predictions


def test_schedule_switches_are_between_rn_visits_and_exclude_first_recruitment():
    visits = L.D.schedule()
    report = L.summarize(visits, *ideal(visits))
    json.dumps(report, allow_nan=False)
    for arm in L.ARMS:
        row = report["arms"][arm]
        whole, late = row["whole"], row["late"]
        assert row["decision"]["passed"]
        assert whole["changes_including_first"]["latency"][0] == 4
        assert len(whole["changes_including_first"]["visits"]) == 15
        assert whole["changes"]["latency"] == [int(arm == "Hidden")]*14
        assert whole["repeats"]["latency"] == [0]*4
        assert whole["s_returns"]["latency"] == [0]*9
        assert whole["s_after_four"]["windows"] == 23996
        assert whole["s_after_four"]["wrong_routes"] == 0
        assert late["changes"]["latency"] == [int(arm == "Hidden")]*11
        assert late["changes"]["first"]["hits"] == (176 if arm == "Visible" else 0)
        assert late["changes"]["later_wrong"] == late["all"]["assignment_errors"] == 0
        assert late["all"]["windows"] == 57000
        assert report["events"][arm] == [dict(window=636, kind="N", exposure=4, slot=0,
                                             trigger_kinds=["N"]*4),
                                        dict(window=1430, kind="S", exposure=4, slot=3,
                                             trigger_kinds=["S"]*4)]
        # R was already in progress. Exclude no extra pair at window 6001.
        r = late["kinds"]["R"]
        assert r["paired"]["n"]-r["outside_first_pair"]["n"] == r["first"]["n"]
        assert row["early"]["kinds"]["R"]["windows"]+r["windows"] == 12000


def tiny():
    return [dict(kind=k, start=8*i, stop=8*i+8) for i,k in enumerate("RNSRSRN")]


def test_trigger_can_reassign_two_previous_r_windows_without_repredicting_them():
    visits = tiny()
    traces, truth, preds = ideal(visits)
    t = traces["Hidden"]
    t["event"][11], t["event"][9] = -1, 0
    t["learnslot"][6:8] = 0
    t["after"][9:12] = 0
    t["route"][10:12] = t["match"][10:12] = 0
    preds["Hidden"][10:12] = truth[10:12]
    result = L.summarize(visits, traces, truth, preds, cutoff=24)
    assert result["events"]["Hidden"][0] == dict(window=10, slot=0, kind="N", exposure=2,
                                                 trigger_kinds=["R", "R", "N", "N"])
    r, n = (row["arms"]["Hidden"] for row in result["visits"][:2])
    assert r["extra_assignments"] == 2
    assert r["wrong_routes"] == r["wrong_pages"] == 0
    assert n["latency"] == 2 and n["missed_assignments"] == 0


def test_failed_recovery_false_switch_and_wrong_learning_are_distinct():
    visits = tiny()
    traces, truth, preds = ideal(visits)
    t = traces["Hidden"]
    # R visit at 24. A wrong route, a correct one, then a harmful reversion.
    t["after"][25] = 0
    t["route"][26] = 0
    t["learnslot"][26] = 0
    t["probe"][25:27] = True
    preds["Hidden"][26, :3] ^= 1
    # The last N visit never recovers. No spurious additional switches there.
    t["route"][48:] = t["after"][48:] = t["learnslot"][48:] = -1
    result = L.summarize(visits, traces, truth, preds, cutoff=24)
    r = result["visits"][3]["arms"]["Hidden"]
    assert r["latency"] == r["before_correct"] == r["after_correct"] == 1
    assert r["first_wrong"] == r["later_wrong"] == r["false_switches"] == 1
    assert r["first"]["hits"] == 0 and r["later"]["hits"] == 109
    assert r["outside_first_pair"]["hits"] == 45 and r["wrong_pages"] == 2
    late = result["arms"]["Hidden"]["late"]
    assert late["changes"]["latency"] == [1, None]
    assert late["all"]["extra_assignments"] == 1
    assert late["all"]["missed_assignments"] == 8
    assert late["all"]["assignment_errors"] == 9
    assert not result["arms"]["Hidden"]["decision"]["passed"]
    assert result["arms"]["Visible"]["decision"]["passed"]


def test_interior_glyph_accuracy_must_pass_on_every_rule():
    visits = tiny()
    traces, truth, preds = ideal(visits)
    for errors in (2, 3):
        p = {k:y.copy() for k,y in preds.items()}
        p["Visible"][34, :errors] ^= 1
        result = L.summarize(visits, traces, truth, p, cutoff=24)
        v = result["arms"]["Visible"]
        assert v["late"]["kinds"]["S"]["outside_first_pair"]["n"] == 48
        assert v["decision"]["accuracy"] == (errors == 2)
    with pytest.raises(ValueError, match="orders"):
        L.summarize(visits, traces, truth*0, preds, cutoff=24)


def test_previews_include_both_traces_and_neighborhoods():
    visits = [dict(start=0, stop=100), dict(start=100, stop=160)]
    route = np.full((2, 160), -1, np.int8)
    event = route.copy()
    route[0, 35:] = 0
    route[1, 73:] = 3
    event[1, 51] = 3
    probe = np.zeros_like(route, bool)
    probe[0, 114] = True
    idx = L.indices(visits, dict(route=route, after=route.copy(), event=event, probe=probe))
    assert idx.tolist() == [*range(8), *range(33,38), *range(47,56), *range(71,76),
                            99, *range(100,108), *range(112,117), 125, 159]


def test_archive_payloads_and_frozen_integrity(tmp_path, monkeypatch):
    from functools import partial
    from shift_data import render

    schedule = tiny()
    traces, truth, preds = ideal(schedule)
    n = len(truth)
    monkeypatch.setattr(L.D, "schedule", lambda: schedule)
    monkeypatch.setattr(L.D, "COUNTS", dict(R=n))
    monkeypatch.setattr(L, "summarize", partial(L.summarize, cutoff=24))
    cache = tmp_path/"cache"
    for arm in L.ARMS:
        c, folder = cache/arm, tmp_path/"Run"/arm
        c.mkdir(parents=True)
        folder.mkdir(parents=True)
        trace = {k:torch.from_numpy(x) for k,x in traces[arm].items()}
        torch.save(dict(trace, threshold=.05), folder/"controller.pt")
        images = torch.from_numpy(render(preds[arm]))
        torch.save(images, folder/"live.pt")
        torch.save(dict(prediction=images), c/"default.pt")
        torch.save(dict(opening=images, last=images), c/"views.pt")
        torch.save(dict(pixels=torch.from_numpy(render(truth.copy()))[:,None].expand(-1,8,-1,-1)),
                   c/"stream.pt")
    result = L.tables(tmp_path, cache)
    assert L.tables(tmp_path, cache) == result
    with np.load(tmp_path/"timeline.npz") as t, np.load(tmp_path/"previews.npz") as p:
        assert p["opening"].shape == (2, n, 64, 64)
        assert t["hits"].shape == (2, n)
        assert t["hits"][:,24].tolist() == [16, 0]
        assert t["route"][:,24].tolist() == [-1, 0]
        assert t["threshold"].tolist() == [.05, .05]
    torch.save(dict(prediction=torch.zeros_like(images)), cache/"Visible"/"default.pt")
    with pytest.raises(ValueError, match="Altered frozen"):
        L.tables(tmp_path, cache)
