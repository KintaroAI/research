import hashlib

import numpy as np
import pytest
import torch

import trace_check as T


def test_long_gap_and_independent_probes(tmp_path):
    main, saves = T.schedule("Main")
    assert main == [("A", i) for i in range(2400, 3920)]
    assert [t+240000 for t in saves] == [240000, 360000, 500000, 625000, 750000, 875000, 1000000]
    for arm in T.LONG:
        (tmp_path/arm).mkdir()
    assert T.study(tmp_path) == T.LONG
    for arm, t in T.PROBES.items():
        assert t in saves and t+240000 == 1000*int(arm[4:])
        plan, times = T.schedule(arm)
        assert plan == [("Discs", i) for i in range(960, 972)]
        assert times == (0, 500, 1000, 2000, 6000)
        step = (1200000+t)//500*469
        path = tmp_path/"Main"/f"{t}.pt"
        torch.save(dict(tick=t, updates=step), path)
        assert T.source(tmp_path/arm, None)[0] == dict(arm="Main", tick=t)
        torch.save(dict(tick=t, updates=step-1), path)
        with pytest.raises(ValueError, match="probe fork"):
            T.source(tmp_path/arm, None)
    (tmp_path/"Swap").mkdir()
    with pytest.raises(ValueError, match="complete study"):
        T.study(tmp_path)


def test_replay_matches_the_actual_odd_episodes(tmp_path, monkeypatch):
    plan, times = T.schedule("Replay")
    assert times == (0, 40000, 81000, 122000, 163000, 204000, 245000, 246000)
    assert [i for k, i in plan if k == "A"] == list(range(1920, 2400))
    chosen = [357, 735, 844, 326, 173, 536, 771, 723, 280, 455, 541, 236]
    assert [i for k, i in plan if k == "Discs"] == chosen
    records = np.arange(2412)
    (tmp_path/"Run").mkdir()
    np.savez(tmp_path/"Run"/"training.npz", sha256=records)
    indices = np.c_[records[1920:2400].reshape(6, 80), (2*np.array(chosen)+1).reshape(6, 2)].ravel()
    monkeypatch.setattr(T.R, "trace", lambda folder, n: (None, indices))
    T.traces(tmp_path/"Replay", plan, tmp_path)
    indices[80] = 2400
    with pytest.raises(AssertionError):
        T.traces(tmp_path/"Replay", plan, tmp_path)


def test_group_partition_in_flat_parameter_order():
    from latent_wm import Predictor

    net = Predictor(64, 4, 16, 8, 192, 6, 4, block=2)
    index = T.groups()
    offset = 0
    for key, param in net.named_parameters():
        end = offset+param.numel()
        if key.startswith("blocks."):
            group = 1+int(key.split(".")[1])
        else:
            group = 8 if key.startswith(("out.", "norm.")) else 7
        assert (index[offset:end] == group).all()
        offset = end
    assert offset == len(index) == 2699200


def test_derived_slow_snapshots_require_cast_and_no_training(tmp_path, monkeypatch):
    monkeypatch.setattr(T.C.F, "PARAMETERS", 3)
    for arm in T.MEMORY:
        (tmp_path/arm).mkdir()
    slow = torch.tensor([.123456789, 1.23456789, -12.3456789], dtype=torch.float64)
    torch.save(slow, tmp_path/"Live"/"slow_3000.pt")
    state = dict(mode="Pixels", tick=3000, seed=1, base_sha256=T.C.F.SHA256, updates=0,
                 input_sha256=hashlib.sha256().hexdigest(), moments=torch.zeros(2, 3), weights=slow.float())

    def verify(**changes):
        torch.save(dict(state, **changes), tmp_path/"Slow"/"3000.pt")
        T.inference(tmp_path/"Slow", [3000], dict(inference_only=True), None)

    verify()
    with pytest.raises(ValueError, match="derived snapshot"):
        verify(weights=slow.float()+.001)
    with pytest.raises(ValueError, match="derived snapshot"):
        verify(moments=torch.ones(2, 3))
    with pytest.raises(ValueError, match="inference clock"):
        verify(updates=1)


def test_recovery_keeps_negative_shares_and_guards_a():
    rates = {i: dict(A=90, Discs=10) for i in range(10)}
    rates[9]["Discs"] = 50
    rates[1]["Discs"] = 6
    rates[2] = dict(A=84, Discs=40)
    result = T.rescue(rates)
    assert result["replacements"]["1"]["recovered_pct"] == -10
    assert not result["any_half"] and not result["any_substantial"]
    rates[3] = dict(A=85, Discs=20)
    assert T.rescue(rates)["any_substantial"] and not T.rescue(rates)["any_half"]
    rates[3]["Discs"] = 30
    assert T.rescue(rates)["any_half"]


def test_replay_minimum_and_endpoint_letter_guard():
    def scores(arm, food):
        return {t: dict(A=90, Discs=55 if t == 0 else food) for t in T.R.schedule(arm)[1]}

    past = {"G40": scores("G40", 47), "G240": scores("G240", 10)}
    now = scores("G40", 45)
    now[246000] = dict(A=85, Discs=12)
    assert T.replay(now, past)["protective"]
    now[81000]["Discs"] = 42
    result = T.replay(now, past)
    assert result["competitive"] and not result["protective"]
    assert result["worst_food_pct"]["Replay"] == 42
    assert result["endpoint_food_pct"]["Replay"] == 12
    now[246000]["A"] = 84
    assert not T.replay(now, past)["competitive"]


def test_live_decision_uses_pre_visit_comparator_and_separate_slow_diagnostic():
    rates = {arm: {0: dict(A=90, Discs=55), 240000: dict(A=85, Discs=v)}
             for arm, v in zip(T.MEMORY, [20, 45], strict=True)}
    spacing = {"G240": {240000: dict(A=90, Discs=10), 246000: dict(A=90, Discs=50)}}
    past = {"Run": {960000: dict(A=90, Discs=55), 1200000: dict(A=90, Discs=12)}}
    result = T.memory(rates, spacing, past)
    assert result["food_gain_pp"] == 10 and result["improved"]
    assert result["slow_within_ten"] and not result["within_ten"]
    assert result["ordinary"]["240000"]["Discs"] == 12
    rates["Live"][240000]["A"] = 84
    assert not T.memory(rates, spacing, past)["improved"]


def test_million_tick_probe_requires_both_measures_against_both_controls():
    def scores(start, end):
        return {0: dict(Discs=start), 2000: dict(Discs=end)}

    past = {"Experienced": scores(10, 50), "Letters": scores(5, 25), "Fresh": scores(2, 4)}
    rates = {name: scores(10, 40) for name in T.PROBES}
    result = T.savings(rates, past)
    assert result["retained"] and result["substantial"]
    assert list(result["probes"]) == ["240000", "500000", "750000", "1000000"]
    rates["Back1000"] = scores(11, 40)
    result = T.savings(rates, past)
    assert not result["retained"]
    assert result["probes"]["1000000"]["controls"]["Letters"]["gain_lead_pp"] == 9
