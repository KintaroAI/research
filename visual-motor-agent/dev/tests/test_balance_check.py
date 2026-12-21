import hashlib
import json

import numpy as np
import pytest
import torch

import balance_check as B


def test_schedules_select_original_episodes_and_only_complete_studies(tmp_path):
    for arm in B.THIRD:
        (tmp_path/arm).mkdir()
        plan, times, parent = B.schedule(arm)
        assert parent == 240 and plan == [("D", i) for i in range(192)]
        assert times == (0, 500, 3000, 12000, 24000, 48000, 72000, 96000)
    assert B.study(tmp_path) == B.THIRD
    (tmp_path/"Dual").rmdir()
    with pytest.raises(ValueError, match="complete study"):
        B.study(tmp_path)
    plan, _, parent = B.schedule("Quarter")
    assert parent == 247 and plan == [("A", i) for i in range(1920, 2400)]
    plan, times, parent = B.schedule("DualReplay")
    assert parent == 246 and times[-2:] == (245000, 246000)
    assert [k for k, i in plan] == (["A"]*80+["Discs"]*2)*6
    assert [i for k, i in plan if k == "Discs"] == [357, 735, 844, 326, 173, 536, 771, 723, 280, 455, 541, 236]
    with pytest.raises(ValueError, match="previously seen"):
        B.frames("Discs", 960, None)
    plan, times, parent = B.schedule("Long")
    assert parent == 248 and plan == [("A", i) for i in range(2400, 3920)]
    assert [t+240000 for t in times] == [240000, 360000, 500000, 625000, 750000, 875000, 1000000]
    assert B.schedule("LongSlow") == ([], times, 248)


def test_held_substitution_reproduces_first_and_last_original_episodes():
    for i, digest in ((0, "39dce1a565814df464780e479259d70fe8a0c4548242f53fd4b69d5c43a7b35b"),
                      (191, "a8ae3f16576eeb8c9bf057ae60c301ec959bbdd2082aaf38340af0897fd0bc25")):
        x = B.frames("D", i, None)
        assert hashlib.sha256(x).hexdigest() == digest
        assert np.all(x[:7] == x[0]) and np.any(x[7] != x[0])
        np.testing.assert_array_equal(x[112:], x[:-112])


@pytest.mark.parametrize("arm,rate,split", [
    ("Quarter", 7.5e-6, False), ("Standard", 3e-5, False), ("Reduced", 7.5e-6, False),
    ("Dual", 3e-5, True), ("DualReplay", 3e-5, True), ("Long", 3e-5, True)])
def test_restored_metadata_requires_rate_split_and_clock(arm, rate, split):
    source = {"experiment": 247 if arm == "Long" else 241}
    step = 1125600 if arm == "Long" else 900480
    device = "NVIDIA GeForce RTX 3090" if arm in B.THIRD else "NVIDIA GeForce RTX 4090"
    info = dict(initial_sha256="fork", prior_updates=step, source=source, reset=False,
                model={}, lr=rate, device=device, memory=dict(slow=3000, decay=1000) if split else None,
                frames_sha256=B.X.TAPE if arm == "DualReplay" else None)
    B.metadata(arm, info, "fork", step, source, {})
    for key, wrong in (("prior_updates", 0), ("lr", 2*rate), ("reset", True), ("memory", {})):
        with pytest.raises(ValueError, match=key):
            B.metadata(arm, dict(info, **{key: wrong}), "fork", step, source, {})


def test_long_continues_float64_slow_weights_with_residual(tmp_path, monkeypatch):
    parent = tmp_path/"Live"
    parent.mkdir()
    live = torch.tensor([.5, -.5, 1.])
    slow = live.double()+1.e-10
    assert torch.equal(live, slow.float())
    torch.save(dict(tick=240000, updates=1125600, base_sha256=B.C.F.SHA256, weights=live), parent/"240000.pt")
    torch.save(slow, parent/"slow_240000.pt")
    for key, name in (("LIVE", "240000.pt"), ("SLOW", "slow_240000.pt")):
        monkeypatch.setattr(B, key, hashlib.sha256((parent/name).read_bytes()).hexdigest())
    meta, source, inherited = B.parent("Long", None, tmp_path)
    assert meta["slow_sha256"] == B.SLOW and meta["sha256"] == B.LIVE
    torch.save(inherited, tmp_path/"slow_0.pt")
    assert torch.equal(B.slow_start(tmp_path, inherited, source["weights"]), slow)
    monkeypatch.setattr(B.C.F, "PARAMETERS", 3)
    with pytest.raises(ValueError, match="start at the live"):
        B.slow_start(tmp_path, None, live)
    torch.save(live.double(), tmp_path/"slow_0.pt")
    B.slow_start(tmp_path, None, live)
    with pytest.raises(ValueError, match="inherited"):
        B.slow_start(tmp_path, inherited, live)
    torch.save(live.double(), parent/"slow_240000.pt")
    with pytest.raises(ValueError, match="endpoint"):
        B.parent("Long", None, tmp_path)


def test_longslow_requires_exact_derived_snapshots_and_no_trace(tmp_path, monkeypatch):
    monkeypatch.setattr(B.C.F, "PARAMETERS", 2)
    monkeypatch.setattr(B, "forecasts", lambda folder, times, model, score: {})
    for arm in B.LONG:
        (tmp_path/arm).mkdir()
    folder = tmp_path/"LongSlow"
    times = B.schedule("LongSlow")[1]
    info = dict(arm=folder.name, tests=["A", "Discs"], saves=times, inference_only=True, seed=1,
                mode="Pixels", base_sha256=B.C.F.SHA256)
    (folder/"info.json").write_text(json.dumps(info))
    for t in times:
        slow = torch.tensor([.123456789, t], dtype=torch.float64)
        torch.save(slow, tmp_path/"Long"/f"slow_{t}.pt")
        row = dict(mode="Pixels", seed=1, base_sha256=B.C.F.SHA256, tick=t, updates=0,
                   input_sha256=hashlib.sha256().hexdigest(), weights=slow.float(), moments=torch.zeros(2, 2))
        torch.save(row, folder/f"{t}.pt")
    B.verify_arm(folder, None, None, None, None, None)
    torch.save(dict(row, weights=slow.float()+1), folder/"760000.pt")
    with pytest.raises(ValueError, match="snapshot"):
        B.verify_arm(folder, None, None, None, None, None)
    (folder/"training.npz").touch()
    with pytest.raises(ValueError, match="frozen"):
        B.verify_arm(folder, None, None, None, None, None)


def test_distances_require_common_fork_and_exclude_moments(tmp_path):
    for arm in ("Quarter", "Live", "G240"):
        folder = tmp_path/arm
        folder.mkdir()
        torch.save(dict(weights=torch.tensor([.5, 1.])), folder/"0.pt")
        torch.save(dict(weights=torch.tensor([3.5, -3.]), moments=torch.ones(2, 2)), folder/"240000.pt")
    assert B.distances(tmp_path, tmp_path, tmp_path) == dict(Quarter=5, Live=5, G240=5)
    torch.save(dict(weights=torch.tensor([.5, 1.1])), folder/"0.pt")
    with pytest.raises(AssertionError):
        B.distances(tmp_path, tmp_path, tmp_path)


def test_quarter_guards_different_comparators():
    def rows(a, food):
        return {0: dict(A=89, Discs=55), 240000: dict(A=a, Discs=food)}

    now, live, baseline = rows(85, 45), rows(90, 50), rows(90, 10)
    result = B.quarter(now, live, baseline, {})
    assert result["protective"] and result["competitive"]
    live[240000]["Discs"] += 1
    result = B.quarter(now, live, baseline, {})
    assert result["protective"] and not result["competitive"]
    baseline[240000]["A"] += 1
    assert not B.quarter(now, live, baseline, {})["protective"]


def test_third_requires_joint_and_retention_at_endpoint_and_separate_first_crossing():
    rates = {name: {0: dict(A=90, D=10, Discs=55, joint=6), 3000: dict(D=65),
                    96000: dict(A=85, D=70, Discs=45, joint=60)} for name in B.THIRD}
    rates["Standard"][3000]["D"] = 70
    rates["Standard"][96000]["joint"] = 59.99
    rates["Dual"][96000]["D"] = 69.99
    result = B.third(rates)["arms"]
    assert result["Standard"]["first_70"] == 3000 and not result["Standard"]["success"]
    assert result["Reduced"]["success"] and result["Reduced"]["delay_ticks"] == 93000
    assert result["Dual"]["first_70"] is result["Dual"]["delay_ticks"] is None
    for key in ("Discs", "A"):
        rates["Reduced"][96000][key] -= .01
        assert not B.third(rates)["arms"]["Reduced"]["success"]
        rates["Reduced"][96000][key] += .01


def test_three_world_recount_excludes_common_answers_from_joint(tmp_path, monkeypatch):
    folder = tmp_path/"Dual"
    right = np.zeros((7, 128, 16), np.uint8)
    substitution = right.copy()
    substitution.flat[:13349] = 1
    perfect = np.ones_like(right, bool)
    hit = perfect.copy()
    hit.flat[:100] = False
    hits = {"A": {0: (perfect, perfect)}, "D": {0: (hit, hit)}}
    truth = {"A": right, "D": substitution}
    pairs = B.X.paired(hits, truth, 0)
    monkeypatch.setattr(B.X, "glyphs", lambda folder, k, *args: (hits[k], truth[k]))
    monkeypatch.setattr(B.X, "motion", lambda *args: None)
    rows = {k: dict(forecast_0=dict(plus7=dict(external=dict(correct=n))))
            for k, n in (("A", 14336), ("D", 14236))}
    rows["Discs"] = dict(copy={}, correct={}, optical={}, forecast_0=dict(food=dict(held=.5)))
    pct = dict(A=100, D=100*14236/14336, Discs=50)
    score = dict(tests=list(rows), saves=[0], results=rows, checkpoints={"0": dict(pct=pct, pairs=pairs)})
    rates = B.forecasts(folder, (0,), None, score)
    assert rates[0]["joint"] == 100*13249/13349 and rates[0]["Discs"] == 50
    pairs["disagree"]["both"] += 1
    with pytest.raises(ValueError, match="paired"):
        B.forecasts(folder, (0,), None, score)


def test_replay_floor_excludes_final_food_but_checks_final_a():
    def scores(minimum):
        return {0: dict(A=90, Discs=55), 40000: dict(A=89, Discs=minimum),
                245000: dict(A=85, Discs=55), 246000: dict(A=85, Discs=10)}

    now, other = scores(45), scores(48)
    live = {0: now[0], 240000: dict(A=90, Discs=50)}
    result = B.reminders(now, other, live)
    assert result["protective"] and result["added"] and result["vs_replay_pp"] == -3
    assert result["food_gain_pp"] == result["a_drop_pp"] == 5
    now[246000]["A"] -= 1
    assert not B.reminders(now, other, live)["protective"]
    assert B.reminders(now, other, live)["added"]
    live[240000]["Discs"] += 1
    assert not B.reminders(now, other, live)["added"]


def test_long_floor_uses_cumulative_gap_and_validates_continuity():
    start = dict(A=90, Discs=55)
    prior = {960000: start, 1008000: dict(A=93, Discs=44), 1200000: dict(A=92, Discs=9)}
    main = {0: prior[1200000], 760000: dict(A=90, Discs=35)}
    live = {name: {0: start, 240000: dict(A=90, Discs=52)} for name in ("Live", "Slow")}
    rates = {name: {0: live[source][240000], 120000: dict(A=90, Discs=45),
                    760000: dict(A=85, Discs=45)}
             for name, source in zip(B.LONG, ("Live", "Slow"), strict=True)}
    rates["Long"][385000] = dict(A=90, Discs=44)
    rates["LongSlow"][760000]["A"] -= 1
    result = B.long_gap(rates, prior, live, main)
    assert result["first_below"] == dict(Long=625000, LongSlow=None, Main=48000)
    assert result["preserved"] and result["improved"] and not result["slow_preserved"]
    rates["LongSlow"][0] = start
    with pytest.raises(ValueError, match="Continuation"):
        B.long_gap(rates, prior, live, main)
