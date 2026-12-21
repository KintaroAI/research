import hashlib
import json

import numpy as np
import pytest
import torch

import revisit_check as V


def test_complete_studies_and_source_schedules(tmp_path):
    for name in V.ADAPTIVE:
        (tmp_path/name).mkdir()
    assert V.study(tmp_path) == V.ADAPTIVE
    (tmp_path/"Split").mkdir()
    with pytest.raises(ValueError, match="complete study"):
        V.study(tmp_path)
    for name in V.THIRD:
        plan, saves = V.schedule(name)
        assert plan == [("D", i) for i in range(192)]
        assert saves == (0, 500, 3000, 12000, 24000, 48000, 72000, 96000)
    assert V.schedule("SurpriseA")[0] == [("A", i) for i in range(1920, 2400)]
    assert V.schedule("SmallReplay") == V.T.schedule("Replay")


def test_substitution_windows_and_incomplete_blocks(monkeypatch):
    assert V.shift_ids() == [108, 1274, 996, 1678, 1574, 1742, 1128, 1730, 1828, 1370, 850, 782]
    assert V.inserted(0) == 0 and V.inserted(469) == 30
    assert V.inserted(469*16) == 469 and V.inserted(90048) == 5628
    current = -np.arange(500)
    monkeypatch.setattr(V.B, "frames", lambda k, i, tape: i*500+np.arange(500))
    np.testing.assert_array_equal(V.next_window(469, current), current[:32])
    for n in (0, 16, 16*468, 16*469, 16*5627):
        j, start = divmod(n//16, 469)
        expected = V.shift_ids()[j]*500+start+np.arange(32)
        np.testing.assert_array_equal(V.next_window(n, current), expected)


def test_separate_replay_hashes_and_combined_loss_clock(tmp_path, monkeypatch):
    folder = tmp_path/"Practice"
    folder.mkdir()
    old = np.random.default_rng(23).integers(256, size=(1920, 32), dtype=np.uint8)
    hashes = old[:2].copy()
    monkeypatch.setitem(V.B.EPISODES, 240, hashlib.sha256(hashes).hexdigest())
    data = dict(starts=np.r_[0:469, 500:969], sha256=hashes, replay_sha256=old[V.shift_ids()],
                losses=np.zeros((938+59, 2), np.float32))

    def read(**changes):
        np.savez(folder/"training.npz", **dict(data, **changes))
        return V.trace(folder, 2, 0., old, None)

    assert len(read()[0]) == 997
    with pytest.raises(ValueError, match="losses"):
        read(losses=data["losses"][:-1])
    with pytest.raises(AssertionError):
        read(replay_sha256=data["replay_sha256"][::-1])
    with pytest.raises(ValueError, match="episode order"):
        read(sha256=hashes[::-1])


def test_visits_omit_every_previously_replayed_id_and_continue_the_letters():
    plan, saves = V.schedule("Visits")
    previous = {j for k, j in V.schedule("SmallReplay")[0] if k == "Discs"}
    replay = [j for k, j in plan if k == "Discs"]
    assert len(plan) == 1558 and len(replay) == len(set(replay)) == 38
    assert set(replay).isdisjoint(previous) and replay[:4] == [259, 447, 5, 214]
    assert replay[-4:] == [168, 567, 463, 470]
    assert [j for k, j in plan if k == "A"] == list(range(2400, 3920))
    assert [k for k, j in plan] == (["A"]*80+["Discs"]*2)*19
    assert [246000+t for t in saves[1:-1]] == [j*41000-1000 for j in range(7, 26)]
    assert saves[-1] == 779000
    assert V.schedule("VisitSlow") == ([], (0, saves[4], saves[9], saves[14], saves[19], 779000))


def test_visits_inherit_the_real_float64_residual(tmp_path, monkeypatch):
    parent = tmp_path/"DualReplay"
    parent.mkdir()
    live = torch.tensor([1., -2.])
    slow = live.double()+1.e-9
    torch.save(dict(weights=live, updates=1131228, tick=246000, base_sha256=V.C.F.SHA256),
               parent/"246000.pt")
    torch.save(slow, parent/"slow_246000.pt")
    monkeypatch.setattr(V, "COMBINED", V.fingerprint(parent/"246000.pt"))
    monkeypatch.setattr(V, "SLOW", V.fingerprint(parent/"slow_246000.pt"))
    meta, state, inherited = V.parent("Visits", None, tmp_path)
    assert meta == dict(experiment=251, tick=246000, sha256=V.COMBINED, slow_sha256=V.SLOW)
    torch.save(inherited, tmp_path/"slow_0.pt")
    assert torch.equal(V.B.slow_start(tmp_path, inherited, state["weights"]), slow)
    torch.save(live.double(), tmp_path/"slow_0.pt")
    with pytest.raises(ValueError, match="inherited"):
        V.B.slow_start(tmp_path, inherited, live)
    torch.save(live.double(), parent/"slow_246000.pt")
    with pytest.raises(ValueError, match="endpoint"):
        V.parent("Visits", None, tmp_path)


def test_slow_probe_uses_exact_cast_and_no_steps(tmp_path, monkeypatch):
    for name in V.LONG:
        (tmp_path/name).mkdir()
    folder = tmp_path/"VisitSlow"
    monkeypatch.setattr(V.C.F, "PARAMETERS", 2)
    monkeypatch.setattr(V, "forecasts", lambda folder, times, model, score: {})
    saves = V.schedule("VisitSlow")[1]
    info = dict(arm="VisitSlow", seed=1, saves=saves, tests=["A", "Discs"], mode="Pixels",
                inference_only=True, base_sha256=V.C.F.SHA256)
    (folder/"info.json").write_text(json.dumps(info))
    for tick in saves:
        s = torch.tensor([.123456789, tick], dtype=torch.float64)
        torch.save(s, tmp_path/"Visits"/f"slow_{tick}.pt")
        state = dict(mode="Pixels", seed=1, tick=tick, weights=s.float(), moments=torch.zeros(2, 2),
                     updates=0, input_sha256=hashlib.sha256().hexdigest(), base_sha256=V.C.F.SHA256)
        torch.save(state, folder/f"{tick}.pt")
    V.arm(folder, None, None, None, None, None, {})
    torch.save(dict(state, updates=1), folder/"779000.pt")
    with pytest.raises(ValueError, match="clock"):
        V.arm(folder, None, None, None, None, None, {})


def test_gate_preupdate_ratio_clip_decay_and_first_window_statistics():
    # Above twice baseline for 32 updates, then below baseline for 32.
    losses = np.zeros((64, 2), np.float32)
    losses[:32] = [2., 1.]
    gate = V.gate_trace(losses, 1.)
    assert gate[31, 0] == pytest.approx(3-2*2**(-32/4096))
    assert gate[31, 1] == pytest.approx(.5)
    assert gate[63, 1] == pytest.approx(.25)
    assert gate[63, 2] == pytest.approx(.25+3.75*.25)
    stats = V.gate_check(losses, gate, 1.)
    assert stats["updates"] == 64 and stats["maximum"] == pytest.approx(2.125)
    assert stats["above_one"] == 54 and stats["first_32"] == np.mean(gate[:32, 2])
    # Reject logging the previous persistence instead of the new one.
    wrong = gate.copy()
    wrong[8, 1:] = gate[7, 1:]
    with pytest.raises(AssertionError):
        V.gate_check(losses, wrong, 1.)
    with pytest.raises(ValueError, match="trace"):
        V.gate_check(losses, gate.astype(np.float32), 1.)


def test_gate_adds_losses_in_double_precision_before_dividing():
    losses = np.array([[1., 2**-26], [.1, 0.]], np.float32)
    b, p, m = V.gate_trace(losses, 1.)[0]
    expected = ((1+2**-26)/(1+1.e-12)-1)*(1-2**(-1/32))
    assert p == expected > 0 and b > 1 and m == .25+3.75*p


@pytest.mark.parametrize("arm", ["Practice", "Gentle", "Split", "SmallReplay", "SurpriseD", "SurpriseA", "Visits"])
def test_rate_and_specialization_settings(arm):
    source = dict(experiment=251 if arm == "Visits" else 241)
    step = 1131228 if arm == "Visits" else 900480
    tape = arm in ("SmallReplay", "Visits")
    info = dict(prior_updates=step, initial_sha256="fork", reset=False, model={}, source=source,
                lr=7.5e-6 if arm in ("SmallReplay", "Gentle") else 3.e-5,
                memory=dict(slow=3000, decay=1000) if arm in V.MEMORY else None,
                frames_sha256=V.X.TAPE if tape else None,
                device="NVIDIA GeForce RTX 4090" if tape else "NVIDIA GeForce RTX 3090")
    if arm in V.ADAPTIVE:
        info["adaptive"] = dict(initial=.01, short=32, long=4096, low=.25, high=4.)
    if arm in V.PRACTICE:
        info["replay_ids"] = V.shift_ids()
    V.metadata(arm, info, {}, source, "fork", step, .01)
    for key in ("lr", "memory", "adaptive", "replay_ids", "prior_updates"):
        with pytest.raises(ValueError):
            V.metadata(arm, dict(info, **{key: "wrong"}), {}, source, "fork", step, .01)


def test_third_first_crossing_and_adaptive_comparison_are_separate():
    start = dict(A=90, D=7, Discs=55, joint=1)
    fixed = {0: start, 96000: dict(A=90, D=75, Discs=40, joint=75)}
    trial = {0: start, 500: dict(D=69), 3000: dict(D=72), 96000: dict(A=85, D=70, Discs=45, joint=60)}
    result = V.compare("SurpriseD", trial, fixed)
    assert result["success"] and result["improved"] and result["first_70"] == 3000
    assert not result["d_70_at_500"] and result["vs_control_pp"]["joint"] == -15
    trial[96000]["joint"] -= .01
    result = V.compare("SurpriseD", trial, fixed)
    assert not result["success"] and result["improved"]
    trial[96000]["D"] -= .01
    assert not V.compare("SurpriseD", trial, fixed)["improved"]
    result = V.compare("Gentle", trial, fixed)
    assert result["control"] == "Reduced" and "improved" not in result


def test_familiar_adaptive_uses_the_original_fork_and_the_live_control():
    trial = {0: dict(A=90, Discs=55), 240000: dict(A=85, Discs=45)}
    fixed = {0: trial[0], 240000: dict(A=90, Discs=41)}
    result = V.compare("SurpriseA", trial, fixed)
    assert result["success"] and not result["improved"] and "first_70" not in result
    fixed[240000]["Discs"] = 40
    assert V.compare("SurpriseA", trial, fixed)["improved"]


def test_replay_checks_worst_and_before_six_independently_of_final_food():
    def rows(food, pre):
        return {0: dict(A=90, Discs=55), 40000: dict(A=90, Discs=food),
                245000: dict(A=85, Discs=pre), 246000: dict(A=85, Discs=15)}

    trial, dual = rows(45, 50), rows(50, 55)
    control = {0: trial[0], 240000: dict(A=90, Discs=45)}
    replay = rows(41, 44)
    result = V.small_replay(trial, replay, dual, control)
    assert result["protective"] and result["added"] and result["competitive"]
    trial[246000]["A"] = 84
    result = V.small_replay(trial, replay, dual, control)
    assert not result["protective"] and result["competitive"]
    dual[40000]["Discs"] += .01
    assert not V.small_replay(trial, replay, dual, control)["competitive"]
    dual[40000]["Discs"] = 50
    dual[245000]["Discs"] += .01
    assert not V.small_replay(trial, replay, dual, control)["competitive"]


def test_visits_include_parent_for_floor_and_average_and_exclude_post_visit_food():
    previous = {t: dict(A=90, Discs=55) for t in V.schedule("SmallReplay")[1]}
    previous[40000]["Discs"] = 45
    previous[245000]["Discs"] = 60
    previous[246000]["Discs"] = 38
    rates = {k: {t: dict(A=85, Discs=55) for t in V.schedule(k)[1]} for k in V.LONG}
    now = rates["Visits"]
    now[0] = previous[246000]
    for t in sorted(now)[-6:-1]:
        now[t]["Discs"] = 51
    now[779000]["Discs"] = 12
    long = {760000: dict(A=90, Discs=41)}
    result = V.visits(rates, previous, long)
    assert result["mean_6_10"] == 56 and result["mean_21_25"] == 51
    assert result["worst_food_pct"] == 45 and len(result["before"]) == 25
    assert result["protective"] and result["sustained"] and result["improved"]
    assert result["before"]["25"] == now[778000] and result["endpoint"]["Visits"] == now[779000]
    now[779000]["A"] = 84
    assert not V.visits(rates, previous, long)["protective"]
    now[778000]["Discs"] -= .1
    result = V.visits(rates, previous, long)
    assert not result["sustained"] and not result["improved"]
    now[0] = previous[245000]
    with pytest.raises(ValueError, match="visit-six"):
        V.visits(rates, previous, long)
