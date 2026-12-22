import numpy as np
import pytest
import torch

import half_replay_check as H


def test_actual_selected_episodes_and_saves():
    plan, selected = H.schedule()
    assert len(plan) == 2024 and selected[-1] == 2047
    assert [i for k, i in plan if k == "Discs"] == [
        357, 844, 173, 771, 280, 541, 259, 5, 480, 633, 909, 721,
        638, 683, 498, 784, 622, 73, 291, 955, 944, 197, 476, 168]
    assert H.SAVES == (0, *(40500*j-500 for j in range(1, 26)))
    for j, t in enumerate(H.SAVES[1:], 1):
        assert plan[t//500-1] == ("A", 1919+j*80)
        assert sum(k == "Discs" for k, _ in plan[:t//500]) == j-1
        if j < 25:
            assert plan[t//500][0] == "Discs"
    assert len(plan)*469 == 949256 and 900480+len(plan)*469 == 1849736


def test_input_order_old_discs_and_first_shared_replay_loss():
    original = np.arange(2070)
    full = np.arange(81*469), original[:492]
    no = np.arange(80*469), original[:2050].reshape(25, 82)[:, :80].ravel()
    half = original[:2050].reshape(25, 82)[:, :81].ravel()[:-1].copy()
    old = np.full(1920, -1)
    for i, (kind, n) in enumerate(H.K.plan()[:2050]):
        if kind == "Discs":
            old[2*n+1] = i
    losses = np.arange(81*469+1)
    losses[-1] = -1  # First divergent update.
    args = losses, half, full, no, original[492:], old
    assert H.inputs(*args) == H.schedule()[0]
    for x, i in [(losses, -2), (no[0], -1), (half, 80), (half, -1),
                 (old, 2*168+1), (no[1], -1)]:
        x[i] += 1
        with pytest.raises(AssertionError):
            H.inputs(*args)
        x[i] -= 1


def test_shared_clocks_moments_and_weight_snapshot(tmp_path):
    folders = trial, small, none = [tmp_path/n for n in (H.NAME, "SmallReplay", H.NONE)]
    w = torch.tensor([1., 2.])
    checkpoint = dict(weights=w, moments=torch.ones(2, 2), tick=0, input_sha256="start", updates=900480)
    state = dict(checkpoint, tick=40000, input_sha256="visit", updates=938000)
    for folder in folders:
        folder.mkdir()
        torch.save(checkpoint, folder/"0.pt")
        torch.save(state, folder/"40000.pt")
    (tmp_path/"weights").mkdir()
    first = tmp_path/"weights/Quarter_01_pre.pt"
    torch.save(w, first)
    args = trial, tmp_path, tmp_path, tmp_path
    H.common_states(*args)
    torch.save(w+1, first)
    with pytest.raises(AssertionError):
        H.common_states(*args)
    torch.save(w, first)
    torch.save(dict(state, updates=937999), none/"40000.pt")
    with pytest.raises(ValueError, match="clock"):
        H.common_states(*args)
    torch.save(state, none/"40000.pt")
    torch.save(dict(checkpoint, moments=torch.zeros(2, 2)), small/"0.pt")
    with pytest.raises(AssertionError):
        H.common_states(*args)


def test_common_pixels_checks_extra_examples(tmp_path, monkeypatch):
    data = dict(A=np.zeros((2, 3, 8, 1, 1), np.uint8), Discs=np.zeros((3, 8, 1, 1), np.uint8))
    arch = dict(A=data["A"][:, :, 6].copy(), A_video=data["A"][:, 0].copy(),
                Discs=data["Discs"][:, 7].copy(), Discs_video=data["Discs"][0].copy())
    monkeypatch.setattr(H.K, "archive", lambda path: arch)
    monkeypatch.setattr(H.Q, "pixels", lambda folder, test, tick: data[test])
    args = tmp_path, tmp_path, tmp_path, tmp_path
    H.common_pixels(*args)
    for block in arch.values():
        block.flat[0] = 10
        with pytest.raises(AssertionError):
            H.common_pixels(*args)
        block.flat[0] = 0


def test_pairs_are_per_target_in_each_control():
    def yes(*which):
        return np.isin(np.arange(8), which)
    first = yes(0, 1, 2, 3)
    targets = {H.NAME: yes(0, 1, 5, 6), H.NONE: yes(1, 4, 6), H.FULL: yes(0, 1, 2, 3, 6)}
    row = H.paired(first, targets)
    assert row["total"] == 8 and row["fork"] == 4
    assert row["from_fork"] == {H.NAME: 2, H.NONE: 1, H.FULL: 4}
    assert row["vs_none"] == dict(both=2, half_only=2, control_only=1, neither=3)
    assert row["vs_full"] == dict(both=3, half_only=1, control_only=2, neither=2)
    with pytest.raises(ValueError, match="targets"):
        H.paired(first, {**targets, H.NONE: yes(0)[:4]})


def histories():
    # Set all three lower bounds exactly at the endpoint.
    trial = {t: dict(A=90., Discs=55.) for t in H.SAVES}
    absent = {t: dict(A=90., Discs=55.) for t in H.Q.SAVES}
    full = {t: dict(A=90., Discs=55.) for t in H.Q.SAVES}
    for j in range(6, 11):
        trial[H.SAVES[j]]["Discs"] = 50.
    for j in range(21, 26):
        trial[H.SAVES[j]] = dict(A=85., Discs=45.)
        absent[j*40000] = dict(A=90., Discs=40.)
        full[j*40000] = dict(A=87., Discs=47.)
    return trial, absent, full


def test_thresholds_and_times_align_by_letter_exposure():
    trial, absent, full = histories()
    curve, decision = H.decisions(trial, absent, full)
    assert set(curve) == {str(t) for t in H.Q.SAVES}
    assert curve["840000"][H.NAME] == trial[H.SAVES[21]]
    assert decision["mean_6_10"] == 50 and decision["mean_21_25"] == 45
    assert decision["first_lead"] == 840000
    assert decision["first_below"] is decision["first_a_below"] is None
    assert decision["vs_none_pp"] == dict(final_food=5, late_food=5, final_a=-5)
    assert decision["vs_full_pp"] == dict(final_food=-2, late_food=-2, final_a=-2)
    assert decision["replacement"]
    trial[H.SAVES[2]]["Discs"] = 44
    trial[H.SAVES[4]]["A"] = 84
    _, decision = H.decisions(trial, absent, full)
    assert decision["first_below"] == 80000 and decision["first_a_below"] == 160000
    assert not decision["protective"] and not decision["replacement"]
    assert decision["within_two"]


@pytest.mark.parametrize("control", [H.NONE, H.FULL])
@pytest.mark.parametrize("field,tick", [("A", 1000000), ("Discs", 840000), ("Discs", 1000000)])
def test_all_signed_comparison_margins_required(control, field, tick):
    trial, absent, full = histories()
    rows = absent if control == H.NONE else full
    rows[tick][field] += 1
    if field == "Discs" and tick == 1000000:
        rows[960000][field] -= 1   # Hold the late mean fixed.
    _, d = H.decisions(trial, absent, full)
    assert d["added"] == (control == H.FULL)
    assert d["within_two"] == (control == H.NONE)
    assert not d["replacement"]


def test_exclude_fork_and_require_sustained_retention():
    trial, absent, full = histories()
    trial[0] = absent[0] = full[0] = dict(A=80, Discs=40)
    trial[H.SAVES[6]]["Discs"] += 1
    _, d = H.decisions(trial, absent, full)
    assert d["worst_food_pct"] == 45 and d["minimum_a_pct"] == 85
    assert d["added"] and d["within_two"] and d["protective"]
    assert not d["sustained"] and not d["replacement"]
    trial[40000]["A"] -= 1
    with pytest.raises(ValueError, match="before first replay"):
        H.decisions(trial, absent, full)
