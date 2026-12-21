"""CPU checks of the four trace experiments with controlled scores and tiny archives."""
import json

import numpy as np
import pytest

import cross_discs
import trace_scores as T


def row(saves, food=50., a=90.):
    return dict(saves=saves, checkpoints={str(t): dict(pct=dict(A=a, Discs=food)) for t in saves})


def test_swap_indices_and_unclipped_signed_rescue():
    arm = row(T.SAVES["Swap"], 10.)
    samples = arm["checkpoints"]
    samples["9"]["pct"]["Discs"] = 60.
    samples["1"]["pct"]["Discs"] = 5.
    samples["2"]["pct"] = dict(A=85., Discs=20.)
    samples["7"]["pct"] = dict(A=84.9, Discs=40.)
    result = T.swap(arm)
    assert result["gap_pp"] == 50. and result["any_substantial"] and not result["any_half"]
    items = result["replacements"]
    assert set(items) == set(map(str, range(1, 9)))
    assert items["1"]["recovered_pct"] == -10.
    assert items["2"] == dict(food_gain_pp=10., recovered_pct=20., a_drop_pp=5., substantial=True, half=False)
    assert not items["7"]["substantial"] and not items["7"]["half"]
    samples["8"]["pct"] = dict(A=85., Discs=35.)
    assert T.swap(arm)["any_half"]
    samples["9"]["pct"]["Discs"] = 10.
    with pytest.raises(ValueError, match="positive"):
        T.swap(arm)


def test_replay_competitive_can_differ_from_protection():
    times = T.SAVES["Replay"]
    assert times == [0, 40000, 81000, 122000, 163000, 204000, 245000, 246000]
    trial = row(times)
    refs = dict(G240=row([0, 240000, 246000], 30.), G40=row(times, 45.))
    refs["G240"]["checkpoints"]["246000"]["pct"]["Discs"] = 99.
    trial["checkpoints"]["81000"]["pct"]["Discs"] = 40.
    trial["checkpoints"]["246000"]["pct"] = dict(A=85., Discs=10.)
    result = T.replay(trial, refs)
    assert result["worst_food_pct"] == dict(G240=30., G40=45., Replay=40.)
    assert result["endpoint_food_pct"] == dict(G240=99., G40=45., Replay=10.)
    assert result["lead_pp"] == 10. and result["vs_g40_pp"] == -5.
    assert result["protective"] and result["competitive"]
    refs["G240"]["checkpoints"]["240000"]["pct"]["Discs"] = 31.
    result = T.replay(trial, refs)
    assert result["competitive"] and not result["protective"]
    trial["checkpoints"]["246000"]["pct"]["A"] = 84.9
    result = T.replay(trial, refs)
    assert not result["competitive"] and not result["a_guard"]


def test_live_comparison_uses_spacing_control_before_return():
    times = T.SAVES["Live"]
    cases = {name: row(times) for name in ("Live", "Slow")}
    old = row([960000+t for t in times], 8.)
    control = row([0, 240000, 246000], 9.)
    control["checkpoints"]["246000"]["pct"]["Discs"] = 50.
    live = cases["Live"]["checkpoints"]
    live["240000"]["pct"] = dict(A=85., Discs=19.)
    result = T.consolidation(cases, old, {"G240": control})
    assert result["ordinary"]["240000"] == dict(A=90., Discs=8.)
    assert result["control"] == dict(A=90., Discs=9.)
    assert result["improved"] and not result["within_ten"] and result["slow_within_ten"]
    live["240000"]["pct"] = dict(A=84., Discs=40.)
    result = T.consolidation(cases, old, {"G240": control})
    assert not result["improved"] and result["within_ten"]
    live["0"]["pct"]["A"] = 75.
    with pytest.raises(ValueError, match="fork"):
        T.consolidation(cases, old, {"G240": control})


def test_savings_requires_score_and_gain_against_each_fixed_control():
    ticks = [0, 500, 1000, 2000, 6000]
    controls = {name: row(ticks, 5.) for name in ("Experienced", "Letters", "Fresh")}
    controls["Experienced"]["checkpoints"]["2000"]["pct"]["Discs"] = 50.
    controls["Letters"]["checkpoints"]["2000"]["pct"]["Discs"] = 25.
    cases = {k: row(ticks, 10.) for k in ("Back500", "Back750", "Back1000")}
    final = cases["Back1000"]["checkpoints"]
    final["2000"]["pct"]["Discs"] = 40.
    result = T.long_gap(cases, controls)
    assert set(result["probes"]) == {"240000", "500000", "750000", "1000000"}
    assert result["tick"] == 2000 and result["drop_pp"] == 10.
    assert result["retained"] and result["substantial"]
    last = result["probes"]["1000000"]
    assert last["gain_pp"] == 30. and last["food_pct"]["6000"] == 10.
    assert last["controls"]["Letters"] == dict(lead_pp=15., gain_lead_pp=10., passed=True)
    final["0"]["pct"]["Discs"] = 11.
    assert not T.long_gap(cases, controls)["retained"]
    final["0"]["pct"]["Discs"] = 0.
    controls["Fresh"]["checkpoints"]["2000"]["pct"]["Discs"] = 31.
    assert not T.long_gap(cases, controls)["retained"]


def test_study_detection_and_references(tmp_path):
    (tmp_path/"Live").mkdir()
    with pytest.raises(ValueError, match="complete"):
        T.study(tmp_path)
    (tmp_path/"Slow").mkdir()
    assert T.study(tmp_path) == ("Live", "Slow")
    (tmp_path/"Replay").mkdir()
    with pytest.raises(ValueError, match="complete"):
        T.study(tmp_path)
    with pytest.raises(ValueError, match="--discs"):
        T.reference(None, "discs")


def test_frozen_swap_interim_and_full_rescore(tmp_path, monkeypatch):
    # One open grid with real glyphs and a tiny mock detector to read +8.
    original = T.C.data.exam

    def small(test):
        source = original(test)
        return {k: source[k][:, :1] for k in ("history", "future")}

    monkeypatch.setattr(T.C.data, "exam", small)
    monkeypatch.setattr(T.C.S, "STARTS", 1)
    monkeypatch.setattr(cross_discs, "ROWS", 1)

    def movie(rate, n=8):
        x = np.zeros((1, n, 64, 64), np.uint8)
        x[:, -1] = rate
        return x

    def score(pixels):
        return dict(food=dict(held=int(pixels[0, 7, 0, 0])/100, misses=5), poison=dict(held=.2))

    monkeypatch.setattr(cross_discs, "cases", lambda: (movie(2, 24), movie(100)))
    monkeypatch.setattr(cross_discs, "score", score)
    exact = T.C.data.render(small("A")["future"])
    folder = tmp_path/"Swap"
    folder.mkdir()
    info = dict(arm="Swap", tests=["A", "Discs"], saves=list(range(10)))
    (folder/"info.json").write_text(json.dumps(info))
    for key in ("optical", *(f"forecast_{i}" for i in range(10))):
        np.savez(folder/f"A_{key}.npz", pixels=exact)
        rate = {"forecast_0": 10, "forecast_1": 5, "forecast_9": 60}.get(key, 20)
        np.savez(folder/f"Discs_{key}.npz", pixels=movie(rate))
    part = T.tables(tmp_path, arm="Swap")
    assert part == json.loads((folder/"scores.json").read_text())
    assert not (tmp_path/"summary.json").exists()
    assert part["checkpoints"]["0"] == dict(pct=dict(A=100., Discs=10.))
    report = T.tables(tmp_path)
    assert report == json.loads((tmp_path/"summary.json").read_text())
    assert report["arms"]["Swap"] == part
    assert report["decision"]["replacements"]["1"]["recovered_pct"] == -10.
    np.savez(folder/"Discs_forecast_1.npz", pixels=movie(80))
    with pytest.raises(ValueError, match="Different archived"):
        T.tables(tmp_path)
    assert part == json.loads((folder/"scores.json").read_text())
