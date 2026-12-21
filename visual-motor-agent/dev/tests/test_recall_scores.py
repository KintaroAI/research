"""Decision boundaries and a small saved-pixel run for tasks 00257–259."""
import json

import numpy as np
import pytest

import cross_discs
import recall_scores as R


def arm(name, food=60., a=90.):
    saves = R.schedule(name)[1]
    return dict(saves=saves, checkpoints={str(t): dict(pct=dict(A=a, Discs=food)) for t in saves})


def test_specific_reacquisition_requires_leads_in_both_score_and_gain():
    arms = {k: arm(k, 10.) for k in R.RESET}
    for name, score in (("Experienced", 50.), ("Letters", 40.), ("Fresh", 35.)):
        arms[name]["checkpoints"]["2000"]["pct"]["Discs"] = score
    result = R.reacquisition(arms)
    assert result["faster"]
    assert result["gain_pp"] == dict(Experienced=40., Letters=30., Fresh=25.)
    assert result["controls"]["Letters"] == dict(lead_pp=10., gain_lead_pp=10., passed=True)
    arms["Experienced"]["checkpoints"]["0"]["pct"]["Discs"] = 11.
    assert not R.reacquisition(arms)["faster"]  # Lead in level alone is insufficient.
    arms["Experienced"]["checkpoints"]["0"]["pct"]["Discs"] = 0.
    arms["Fresh"]["checkpoints"]["2000"]["pct"]["Discs"] = 40.01
    controls = R.reacquisition(arms)["controls"]
    assert controls["Fresh"]["gain_lead_pp"] > 10 and not controls["Fresh"]["passed"]
    assert not R.reacquisition(arms)["faster"]  # Gain alone cannot rescue this comparison.


def test_reverse_uses_original_criteria_and_all_food_checks():
    row = arm("Reverse", food=11.07421875)
    glyph = dict(total=14336, clear_correct=294)
    row["results"] = {"A": {"forecast_0": {"plus7": {"external": glyph}}}}
    rows = row["checkpoints"]
    rows["48000"]["pct"]["A"] = 80.
    rows["240000"]["pct"]["A"] = 16.25
    result = R.reverse(row)
    assert result["food_acquired"]
    assert result["away"]["48000"] == dict(pct=80., drop_pp=10., substantial=True, lost=False)
    assert not result["away"]["240000"]["lost"]
    rows["240000"]["pct"]["A"] = 16.24
    rows["12000"]["pct"]["Discs"] = 11.
    result = R.reverse(row)
    assert result["away"]["240000"]["lost"] and not result["food_acquired"]
    glyph["clear_correct"] -= 1
    with pytest.raises(ValueError, match="fork"):
        R.reverse(row)
    glyph["clear_correct"] += 1
    rows["0"]["pct"]["A"] = 16.
    with pytest.raises(ValueError, match="fork"):
        R.reverse(row)


def test_spacing_exposure_minimum_and_longest_passing_gap():
    arms = {key: arm(key) for key in R.SPACING}
    arms["G240"]["checkpoints"]["240000"]["pct"]["Discs"] = 40.
    # G120 passes despite hitting each lower bound exactly. G60 performs better.
    arms["G120"]["checkpoints"]["120000"]["pct"] = dict(A=85., Discs=50.)
    # A high endpoint cannot compensate for one bad pre-visit result.
    arms["G40"]["checkpoints"]["40000"]["pct"]["Discs"] = 49.99
    # Conversely A must be protected at the endpoint, too.
    arms["G20"]["checkpoints"]["246000"]["pct"]["A"] = 84.99
    result = R.spacing(arms)
    assert result["preferred"] == "G120"
    schedules = result["schedules"]
    assert not schedules["G240"]["protective"] and schedules["G60"]["protective"]
    assert schedules["G120"]["visits"] == [
        dict(tick=120000, a_ticks=120000, discs_ticks=0, food_pct=50., a_pct=85.),
        dict(tick=243000, a_ticks=240000, discs_ticks=3000, food_pct=60., a_pct=90.)]
    assert schedules["G120"]["lead_pp"] == 10.
    assert schedules["G120"]["worst_food_pct"] == 50.
    assert schedules["G120"]["last_food_pct"] == schedules["G120"]["endpoint_food_pct"] == 60.
    assert not schedules["G40"]["protective"] and not schedules["G20"]["protective"]
    assert schedules["G20"]["worst_a_pct"] == 90. and schedules["G20"]["minimum_a_pct"] == 84.99
    for key, count in zip(("G240", "G120", "G60", "G40", "G20"), (1, 2, 4, 6, 12)):
        visits = schedules[key]["visits"]
        assert len(visits) == count
        assert visits[-1]["a_ticks"] == 240000
        assert visits[-1]["discs_ticks"] == 6000 - 6000//count
        assert visits[-1]["tick"] == 246000 - 6000//count


def test_spacing_requires_lead_over_control_and_proximity_to_fork():
    arms = {key: arm(key) for key in R.SPACING}
    arms["G240"]["checkpoints"]["240000"]["pct"]["Discs"] = 50.01
    assert R.spacing(arms)["preferred"] is None
    arms["G240"]["checkpoints"]["240000"]["pct"]["Discs"] = 0.
    for key, row in arms.items():
        if key != "G240":
            row["checkpoints"][str(row["saves"][-2])]["pct"]["Discs"] = 49.99
    assert R.spacing(arms)["preferred"] is None
    arms["G20"]["checkpoints"]["0"]["pct"]["Discs"] = 55.
    with pytest.raises(ValueError, match="fork"):
        R.spacing(arms)


def test_arm_selection_and_bad_metadata(tmp_path):
    with pytest.raises(ValueError, match="complete"):
        R.study(tmp_path)
    (tmp_path/"Reverse").mkdir()
    assert R.study(tmp_path) == ("Reverse",)
    (tmp_path/"Fresh").mkdir()
    with pytest.raises(ValueError, match="complete"):
        R.study(tmp_path)
    info = tmp_path/"Fresh/info.json"
    info.write_text(json.dumps(dict(arm="Fresh", tests=R.TESTS, saves=[0, 2000, 6000])))
    with pytest.raises(ValueError, match="checkpoints"):
        R.score_arm(tmp_path/"Fresh", {})
    info.write_text(json.dumps(dict(arm="Letters", tests=R.TESTS, saves=R.schedule("Fresh")[1])))
    with pytest.raises(ValueError, match="name"):
        R.score_arm(tmp_path/"Fresh", {})


def test_interim_then_full_raw_scores(tmp_path, monkeypatch):
    # Use one grid at all seven ages and a tiny simulated +8 reader.
    original = R.C.data.exam

    def sample(rule):
        example = original(rule)
        return {k: example[k][:, :1] for k in ("history", "future")}

    monkeypatch.setattr(R.C.S, "STARTS", 1)
    monkeypatch.setattr(R.C.data, "exam", sample)
    monkeypatch.setattr(cross_discs, "ROWS", 1)

    def frames(value, length=8):
        x = np.zeros((1, length, 64, 64), np.uint8)
        x[:, -1] = value
        return x

    def score(pixels):
        return {"food": dict(held=int(pixels[0, 7, 0, 0])/100, misses=19),
                "poison": dict(held=.25, misses=3)}

    monkeypatch.setattr(cross_discs, "cases", lambda: (frames(5, 24), frames(100)))
    monkeypatch.setattr(cross_discs, "score", score)
    perfect = R.C.data.render(sample("A")["future"])
    for name in R.RESET:
        folder = tmp_path/name
        folder.mkdir()
        ticks = R.schedule(name)[1]
        (folder/"info.json").write_text(json.dumps(dict(arm=name, tests=R.TESTS, saves=ticks)))
        np.savez(folder/"A_optical.npz", pixels=perfect)
        np.savez(folder/"Discs_optical.npz", pixels=frames(97))
        for t in ticks:
            value = 10 if t == 0 else (50 if name == "Experienced" else 30)
            np.savez(folder/f"A_forecast_{t}.npz", pixels=perfect)
            np.savez(folder/f"Discs_forecast_{t}.npz", pixels=frames(value))
    interim = R.tables(tmp_path, "Experienced")
    path = tmp_path/"Experienced/scores.json"
    assert json.loads(path.read_text()) == interim and not (tmp_path/"summary.json").exists()
    assert interim["checkpoints"]["0"] == dict(pct=dict(A=100., Discs=10.))
    assert interim["results"]["A"]["forecast_500"]["plus7"]["external"]["correct"] == 112
    assert interim["results"]["Discs"]["forecast_500"]["poison"]["misses"] == 3
    report = R.tables(tmp_path)
    assert json.loads((tmp_path/"summary.json").read_text()) == report
    assert report["decision"]["faster"] and report["arms"]["Experienced"] == interim
    np.savez(tmp_path/"Experienced/Discs_forecast_2000.npz", pixels=frames(15))
    with pytest.raises(ValueError, match="Different archived"):
        R.tables(tmp_path)
    assert json.loads(path.read_text()) == interim
