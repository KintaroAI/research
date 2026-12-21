"""Boundary and saved-archive checks for the four revisit studies."""
import json

import numpy as np
import pytest

import cross_discs
import revisit_scores as S


def row(name):
    times = S.SAVES[name]
    data = dict(saves=times, checkpoints={})
    for t in times:
        state = dict(pct=dict(A=90., Discs=50.))
        if name in S.PRACTICE or name == "SurpriseD":
            state["pct"]["D"] = 6.
            state["pairs"] = dict(disagree=dict(total=100, both=60))
        data["checkpoints"][str(t)] = state
    return data


def test_third_rule_needs_endpoint_joint_and_both_old_skills():
    trial, prior = row("Gentle"), row("Gentle")
    for t in (48000, 72000, 96000):
        S.rates(trial, t).update(A=85., D=70., Discs=40.)
    S.rates(prior, 96000).update(A=6., D=90.)
    prior["checkpoints"]["96000"]["pairs"]["disagree"]["both"] = 1
    result = S.compare(trial, prior, "Reduced")
    assert result["success"] and result["first_70"] == 48000
    assert result["vs_control_pp"] == dict(A=79., D=-20., Discs=-10., joint=59.)
    end = S.rates(trial, 96000)
    for key in ("A", "D", "Discs"):
        end[key] -= .01
        assert not S.compare(trial, prior, "Reduced")["success"]
        end[key] += .01
    pair = trial["checkpoints"]["96000"]["pairs"]["disagree"]
    pair["both"] = 59
    assert not S.compare(trial, prior, "Reduced")["success"]
    pair["total"] = 0
    with pytest.raises(ValueError, match="disagreements"):
        S.compare(trial, prior, "Reduced")
    assert S.compare(prior, prior, "Reduced")["first_70"] == 96000


def test_small_replay_three_comparisons_and_separate_post_visit():
    roles = [row("SmallReplay") for _ in range(3)]
    trial, ordinary, dual = roles
    control = row("SurpriseA")
    S.rates(trial, 81000)["Discs"] = 40.
    S.rates(trial, 245000).update(A=85., Discs=55.)
    S.rates(trial, 246000)["Discs"] = 0.
    S.rates(ordinary, 40000)["Discs"] = 41.
    S.rates(dual, 245000)["Discs"] = 60.
    S.rates(dual, 40000)["Discs"] = 45.
    checks = S.small_replay(*roles, control)
    assert checks["worst_food_pct"] == dict(SmallReplay=40., Replay=41., DualReplay=45.)
    assert checks["competitive"] and checks["added"] and checks["protective"]
    assert checks["endpoint"]["SmallReplay"]["Discs"] == 0.
    for t, key in ((81000, "Discs"), (245000, "A"), (245000, "Discs")):
        S.rates(trial, t)[key] -= .1
        assert not S.small_replay(*roles, control)["competitive"]
        S.rates(trial, t)[key] += .1
    S.rates(trial, 246000)["A"] = 84.
    S.rates(control, 240000)["Discs"] += .01
    checks = S.small_replay(*roles, control)
    assert not checks["protective"] and not checks["added"] and checks["competitive"]


def test_improvement_and_absolute_success_are_independent():
    trial, fixed = row("SurpriseD"), row("SurpriseD")
    S.rates(fixed, 96000).update(A=10., D=90., Discs=50.)
    S.rates(trial, 96000).update(A=5., D=85., Discs=55.)
    result = S.compare(trial, fixed, "Dual", True)
    assert result["improved"] and not result["success"] and not result["d_70_at_500"]
    assert result["first_70"] == 96000
    S.rates(trial, 500)["D"] = 70.
    S.rates(trial, 96000)["D"] = 84.99
    result = S.compare(trial, fixed, "Dual", True)
    assert result["d_70_at_500"] and not result["improved"]
    familiar = row("SurpriseA")
    S.rates(familiar, 240000).update(A=85., Discs=40.)
    result = S.compare(familiar, row("SurpriseA"), "Live", True)
    assert result["success"] and not result["improved"] and "first_70" not in result


def test_gate_stats_preserve_precision_and_episode_windows():
    trace = np.zeros((938, 3), np.float64)
    trace[:, 0] = 1.5
    trace[:32, 1] = 1.
    trace[469:, 1] = .2
    trace[:, 2] = .25+3.75*trace[:, 1]
    stats = S.gate_stats(trace, 938)
    assert stats["updates"] == 938 and stats["above_one"] == 32
    assert stats["minimum"] == .25 and stats["maximum"] == stats["first_32"] == 4.
    assert stats["first_469"] == pytest.approx((32*4+437*.25)/469)
    assert stats["last_469"] == stats["multiplier_end"] == 1.
    assert stats["persistence_end"] == .2 and stats["baseline_end"] == 1.5
    assert stats["mean"] == pytest.approx((stats["first_469"]+1)/2)
    with pytest.raises(ValueError, match="trace"):
        S.gate_stats(trace.astype(np.float32), 938)
    trace[-1, 2] = 2.
    with pytest.raises(ValueError, match="values"):
        S.gate_stats(trace, 938)


def test_visit_means_include_parent_and_exclude_after_visit():
    arms = {k: row(k) for k in ("Visits", "VisitSlow")}
    old = row("SmallReplay")
    S.rates(old, 245000)["Discs"] = 60.
    S.rates(old, 246000)["Discs"] = S.rates(arms["Visits"], 0)["Discs"] = 10.
    S.rates(arms["VisitSlow"], 778000).update(A=10., Discs=10.)
    for t in (614000, 655000, 696000, 737000, 778000):
        S.rates(arms["Visits"], t).update(A=85., Discs=47.)
    S.rates(arms["Visits"], 779000)["Discs"] = 1.
    ordinary = dict(saves=[760000], checkpoints={"760000": dict(pct=dict(A=90., Discs=37.))})
    result = S.visits(arms, old, ordinary)
    assert len(result["before"]) == 25 and result["before"]["6"]["Discs"] == 60.
    assert result["worst_food_pct"] == 47. and result["minimum_a_pct"] == 85.
    assert result["mean_6_10"] == 52. and result["mean_21_25"] == 47.
    assert result["sustained"] and result["protective"] and result["improved"]
    S.rates(arms["Visits"], 779000)["A"] = 84.
    assert not S.visits(arms, old, ordinary)["protective"]
    S.rates(arms["Visits"], 779000)["A"] = 90.
    S.rates(old, 40000)["Discs"] = 39.9
    assert not S.visits(arms, old, ordinary)["protective"]
    S.rates(arms["Visits"], 778000)["Discs"] = 46.9
    result = S.visits(arms, old, ordinary)
    assert not result["sustained"] and not result["improved"]
    S.rates(old, 246000)["Discs"] = 11.
    with pytest.raises(ValueError, match="parent"):
        S.visits(arms, old, ordinary)


def test_archives_partial_and_complete(tmp_path, monkeypatch):
    original = S.C.data.exam

    def small(test):
        ex = original(test)
        return {k: ex[k][:, :1] for k in ("history", "future")}

    def movie(rate, length=8):
        return np.full((1, length, 64, 64), rate, np.uint8)

    monkeypatch.setattr(S.C.S, "STARTS", 1)
    monkeypatch.setattr(S.C.data, "exam", small)
    monkeypatch.setattr(cross_discs, "ROWS", 1)
    monkeypatch.setattr(cross_discs, "cases", lambda: (movie(2, 24), movie(100)))
    monkeypatch.setattr(cross_discs, "score", lambda x: dict(food=dict(held=int(x[0, -1, 0, 0])/100)))
    controls = {}
    for name, prior in S.PRACTICE.items():
        folder = tmp_path/name
        folder.mkdir()
        saves = S.SAVES[name]
        info = dict(arm=name, tests=["A", "D", "Discs"], saves=saves)
        (folder/"info.json").write_text(json.dumps(info))
        for test in ("A", "D"):
            ex = small(test)
            correct = S.C.data.render(ex["future"])
            np.savez(folder/f"{test}_optical.npz", pixels=correct)
            for t in saves:
                np.savez(folder/f"{test}_forecast_{t}.npz", pixels=correct)
        for key in ("optical", *(f"forecast_{t}" for t in saves)):
            np.savez(folder/f"Discs_{key}.npz", pixels=movie(60))
        if name == "Practice":
            with pytest.raises(ValueError, match="complete"):
                S.study(tmp_path)
            partial = S.tables(tmp_path, arm=name)
            assert partial == json.loads((folder/"scores.json").read_text())
            assert not (tmp_path/"summary.json").exists()
        controls[prior] = partial
    baseline = dict(Run=dict(checkpoints={"960000": dict(pct=dict(A=100., Discs=60.))}))
    for name, report in (("discs", baseline), ("third", dict(arms=controls))):
        path = tmp_path/name
        path.mkdir()
        (path/"summary.json").write_text(json.dumps(report))
    args = dict(out=tmp_path, discs=tmp_path/"discs", third=tmp_path/"third")
    report = S.tables(**args)
    assert report == json.loads((tmp_path/"summary.json").read_text())
    assert report["decision"]["arms"]["Split"]["success"]
    assert report["decision"]["arms"]["Split"]["first_70"] == 0
    assert report["arms"]["Gentle"]["checkpoints"]["96000"]["pairs"]["all"]["both_clear"] == 112
    np.savez(tmp_path/"Practice"/"Discs_forecast_0.npz", pixels=movie(80))
    with pytest.raises(ValueError, match="Different archived"):
        S.tables(**args)
