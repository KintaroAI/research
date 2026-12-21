import hashlib
import json

import numpy as np
import pytest
import torch

import recall_check as R


@pytest.mark.parametrize("group", (R.RETURN, R.REVERSE, R.SPACING))
def test_one_complete_study(tmp_path, group):
    for arm in group:
        (tmp_path/arm).mkdir()
    assert R.study(tmp_path) == group
    (tmp_path/("G240" if group != R.SPACING else "Fresh")).mkdir()
    with pytest.raises(ValueError, match="complete study"):
        R.study(tmp_path)


def test_reset_and_reverse_use_the_same_discs_prefix():
    stream, times = R.schedule("Reverse")
    assert times == (0, 3000, 12000, 48000, 96000, 144000, 192000, 240000)
    assert stream == [("Discs", j) for j in range(960, 1440)]
    for arm in R.RETURN:
        assert R.schedule(arm) == (stream[:12], (0, 500, 1000, 2000, 6000))


@pytest.mark.parametrize("arm,visits", list(zip(R.SPACING, (1, 2, 4, 6, 12), strict=True)))
def test_spacing_world_order_and_only_pre_visit_checks(arm, visits):
    stream, times = R.schedule(arm)
    assert [j for k, j in stream if k == "A"] == list(range(1920, 2400))
    assert [j for k, j in stream if k == "Discs"] == list(range(960, 972))
    assert [k for k, j in stream] == (["A"]*(480//visits) + ["Discs"]*(12//visits))*visits
    switches = [500*i for i in range(1, len(stream))
                if stream[i-1][0] == "A" and stream[i][0] == "Discs"]
    assert times == (0, *switches, 246000)
    assert times[-2] == 246000-6000//visits


@pytest.mark.parametrize("reset", (True, False))
def test_optimizer_clock_moments_and_weights(tmp_path, monkeypatch, reset):
    monkeypatch.setattr(R.C.F, "PARAMETERS", 3)
    w, m = torch.arange(3.).float(), torch.ones(2, 3)
    parent = dict(weights=w, moments=m, updates=900480)
    expected = dict(mode="Pixels", seed=1, base_sha256=R.C.F.SHA256, tick=0,
                    weights=w, moments=m*0 if reset else m, updates=0 if reset else 900480,
                    input_sha256=hashlib.sha256().hexdigest())

    def read(**change):
        torch.save(dict(expected, **change), tmp_path/"0.pt")
        return R.initial(tmp_path, parent, reset)

    assert read()[2] == expected["updates"]
    with pytest.raises(ValueError, match="moments"):
        read(moments=expected["moments"]+1)
    with pytest.raises(ValueError, match="clock"):
        read(updates=expected["updates"]+1)
    with pytest.raises(ValueError, match="inherited predictor"):
        read(weights=w+1)
    with pytest.raises(ValueError, match="digest"):
        read(input_sha256="wrong")


def test_trace_window_cannot_cross_an_episode(tmp_path):
    starts = np.r_[0:469, 500:969]
    losses = np.zeros((938, 2), np.float32)
    hashes = np.zeros((2, 32), np.uint8)

    def read():
        np.savez(tmp_path/"training.npz", starts=starts, losses=losses, sha256=hashes)
        return R.trace(tmp_path, 2)

    np.testing.assert_array_equal(read()[1], hashes)
    losses[0, 0] = np.nan
    with pytest.raises(ValueError, match="loss trace"):
        read()
    losses[0, 0] = 0
    starts[469] = 499
    with pytest.raises(AssertionError):
        read()


def test_reacquisition_must_beat_each_control_on_gain_and_level():
    values = {"Experienced": (20, 50), "Fresh": (0, 20), "Letters": (20, 40)}
    rates = {a: {0: {"Discs": x}, 2000: {"Discs": y}} for a, (x, y) in values.items()}
    assert R.reacquisition(rates)["faster"]
    rates["Fresh"][2000]["Discs"] = 21
    rates["Letters"][0]["Discs"] = 35
    rates["Letters"][2000]["Discs"] = 41
    result = R.reacquisition(rates)
    assert not result["faster"]
    assert result["controls"]["Fresh"] == dict(lead_pp=29, gain_lead_pp=9, passed=False)
    assert result["controls"]["Letters"] == dict(lead_pp=9, gain_lead_pp=24, passed=False)


def test_reverse_distinguishes_substantial_loss_and_maintenance():
    rates = {0: dict(A=88, Discs=56), 48000: dict(A=78, Discs=R.FOOD_FLOOR),
             240000: dict(A=16.25, Discs=60)}
    result = R.reverse(rates)
    assert result["food_acquired"]
    assert result["away"]["48000"]["substantial"] and not result["away"]["240000"]["lost"]
    rates[12000] = dict(A=80, Discs=11)
    rates[240000]["A"] = 16
    assert not R.reverse(rates)["food_acquired"]
    assert R.reverse(rates)["away"]["240000"]["lost"]


def test_acquisition_needs_both_parent_checks_and_clear_hits(tmp_path, monkeypatch):
    rows = {"A": {}, "Discs": {}}
    for name, glyphs, food in (("copy", 0, 22), ("forecast_0", 7, 21),
                               ("forecast_959500", 12000, 1100), ("forecast_960000", 12300, 1150)):
        rows["A"][name] = dict(plus7=dict(external=dict(clear_correct=glyphs, correct=glyphs)))
        rows["Discs"][name] = dict(food=dict(held=food/2048))
    fork = dict(correct=12300, clear_correct=12000)

    def check():
        raw = json.dumps(dict(Run=dict(results=rows))).encode()
        monkeypatch.setattr(R, "SUMMARY", hashlib.sha256(raw).hexdigest())
        (tmp_path/"summary.json").write_bytes(raw)
        R.prior_acquisition(tmp_path, fork)

    check()
    fork["clear_correct"] = 7
    with pytest.raises(ValueError, match="original A"):
        check()
    fork["clear_correct"] = 12000
    rows["A"]["forecast_959500"]["plus7"]["external"]["clear_correct"] = 7
    with pytest.raises(ValueError, match="pre-gap"):
        check()


def test_spacing_uses_minima_all_check_guard_and_longest_qualifying_gap():
    rates = {arm: {t: dict(A=85 if t else 90, Discs=40 if t else 50)
                   for t in R.schedule(arm)[1]} for arm in R.SPACING}
    rates["G240"][240000]["Discs"] = 30
    rates["G120"][120000]["Discs"] = 39
    rates["G60"][246000]["A"] = 84
    rates["G40"][246000]["Discs"] = 20
    result = R.spacing(rates)
    assert result["preferred"] == "G40"
    assert result["schedules"]["G120"]["worst_food_pct"] == 39
    assert result["schedules"]["G120"]["last_food_pct"] == 40
    assert result["schedules"]["G60"]["minimum_a_pct"] == 84
    assert result["schedules"]["G60"]["worst_a_pct"] == 85
    row = result["schedules"]["G40"]
    assert row["visits"][-1] == dict(tick=245000, a_ticks=240000, discs_ticks=5000,
                                     food_pct=40, a_pct=85)
    assert row["protective"] and row["endpoint_food_pct"] == 20
    rates["G240"][240000]["Discs"] = 31
    assert R.spacing(rates)["preferred"] is None
