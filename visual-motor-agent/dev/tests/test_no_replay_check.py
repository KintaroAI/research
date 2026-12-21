import numpy as np
import pytest
import torch

import no_replay_check as Q


def test_schedule_without_reminders_or_followup():
    assert Q.SAVES == tuple(40000*j for j in range(26))
    original = Q.K.plan()[:Q.K.END]
    episodes = [i for k, i in original if k == "A"]
    assert episodes == list(range(1920, 3920))
    assert len(episodes)*469 == 938000
    assert episodes[480] == 2400
    for j in range(1, 26):
        before = original[:Q.K.episode(j, "pre")]
        assert [i for k, i in before if k == "A"] == episodes[:80*j]
        assert sum(k == "Discs" for k, _ in before) == 2*(j-1)


def test_training_prefix_checks_trace_state_clock_and_previsit_weights(tmp_path, monkeypatch):
    new, old, replay = tmp_path/"QuarterLong", tmp_path/"Quarter", tmp_path/"weights"
    for folder in (new, old, replay):
        folder.mkdir()
    losses = np.zeros((480*469, 2), np.float32)
    hashes = np.zeros((480, 32), np.uint8)
    monkeypatch.setattr(Q.R, "trace", lambda folder, n: (losses.copy(), hashes.copy()))
    vector = torch.tensor([.5, .75])
    model = dict(weights=vector, moments=torch.ones((2, 2)), updates=900480)
    for folder in (new, old):
        torch.save(model, folder/"0.pt")
        torch.save(dict(model, updates=1125600), folder/"240000.pt")
    torch.save(dict(weights=vector), new/"40000.pt")
    torch.save(vector, replay/"Quarter_01_pre.pt")

    new_losses = np.pad(losses, ((0, 1), (0, 0)))
    new_losses[-1] = 1.  # vm-00249 ends before this update
    inputs = np.pad(hashes, ((0, 1), (0, 0)))
    args = new, tmp_path, tmp_path, new_losses, inputs
    Q.check_prefix(*args)
    for values in (inputs, new_losses):
        values[-2, 0] = 1
        with pytest.raises(AssertionError):
            Q.check_prefix(*args)
        values[-2, 0] = 0
    torch.save(vector+1, replay/"Quarter_01_pre.pt")
    with pytest.raises(AssertionError):
        Q.check_prefix(*args)
    torch.save(vector, replay/"Quarter_01_pre.pt")
    for key in ("weights", "moments"):
        state = dict(model, updates=1125600)
        state[key] = state[key]+1
        torch.save(state, new/"240000.pt")
        with pytest.raises(AssertionError):
            Q.check_prefix(*args)
    torch.save(model, new/"240000.pt")
    with pytest.raises(ValueError, match="prefix"):
        Q.check_prefix(*args)


def test_previsit_requires_exact_scored_and_video_pixels(monkeypatch, tmp_path):
    arrays = {"A": np.zeros((2, 3, 8, 1, 1), np.uint8), "Discs": np.zeros((3, 8, 1, 1), np.uint8)}
    observed = dict(A=arrays["A"][:, :, 6].copy(), A_video=arrays["A"][:, 0].copy(),
                    Discs=arrays["Discs"][:, 7].copy(), Discs_video=arrays["Discs"][0].copy())
    monkeypatch.setattr(Q, "pixels", lambda folder, test, tick: arrays[test])
    monkeypatch.setattr(Q.K, "archive", lambda path: observed)
    Q.same_forecasts(tmp_path, tmp_path, tmp_path)
    for a in observed.values():
        a.flat[0] = 1
        with pytest.raises(AssertionError):
            Q.same_forecasts(tmp_path, tmp_path, tmp_path)
        a.flat[0] = 0


def test_target_pair_orientation_and_original_identity():
    def flags(indices):
        return np.isin(np.arange(8).reshape(4, 2), indices)
    start = flags([0, 1, 2, 4, 5])
    end = dict(QuarterLong=flags([0, 1, 2, 3]), Quarter=flags([0, 2, 4, 5, 6]),
               Split=flags([0, 1, 7]), Long=flags([1, 3]))
    row = Q.pairs(start, end)
    assert row == dict(total=8, fork=5, both=2, without_only=2, replay_only=3, neither=1,
                       hits=dict(QuarterLong=4, Quarter=5, Split=3, Long=2),
                       from_fork=dict(QuarterLong=3, Quarter=4, Split=2, Long=1))
    with pytest.raises(ValueError, match="flags"):
        Q.pairs(start, dict(end, Long=start.astype(int)))
    with pytest.raises(ValueError, match="flags"):
        Q.pairs(start, dict(end, Long=start.ravel()))


def traces():
    return tuple({t: dict(A=90., Discs=55.) for t in Q.SAVES} for _ in range(2))


def test_no_breach_and_strictly_matched_start():
    trial, replay = traces()
    for t in Q.SAVES[1:]:
        trial[t]["Discs"] = 60
    replay[40000]["Discs"] = 60
    curve, result = Q.decisions(trial, replay, {})
    assert set(curve) == {str(t) for t in Q.SAVES}
    assert result["worst_food_pct"] == 60
    assert result["protective"] and result["sustained"]
    assert result["first_below"] is result["first_lead"] is None
    assert not result["added"]
    for t in (0, 40000):
        replay[t]["A"] -= 1
        with pytest.raises(ValueError, match="before replay"):
            Q.decisions(trial, replay, {})
        replay[t]["A"] += 1


def test_predeclared_slices_and_inclusive_boundaries():
    trial, replay = traces()
    for j in range(6, 11):
        trial[j*40000]["Discs"] = 50
    for j in range(21, 26):
        trial[j*40000]["Discs"] = 45
        replay[j*40000]["Discs"] = 50
    trial[120000]["A"] = 85
    replay[1000000]["A"] = 85
    curve, result = Q.decisions(trial, replay, {})
    assert result["mean_6_10"] == 50 and result["mean_21_25"] == 45
    assert result["first_below"] is None and result["first_lead"] == 240000
    assert result["protective"] and result["sustained"] and result["added"]
    assert result["final_food_gain_pp"] == result["late_food_gain_pp"] == result["final_a_drop_pp"] == 5
    assert curve["1000000"]["replay_gain_pp"] == dict(A=-5, Discs=5)
    trial[320000]["A"] = 84
    assert not Q.decisions(trial, replay, {})[1]["protective"]
    trial[320000]["A"] = 90
    trial[880000]["Discs"] = 44
    result = Q.decisions(trial, replay, {})[1]
    assert result["first_below"] == 880000
    assert not result["protective"] and not result["sustained"]


@pytest.mark.parametrize("missing", ("late", "final", "letters"))
def test_replay_requires_both_food_gains_and_letter_guard(missing):
    trial, replay = traces()
    for t in Q.SAVES[-5:]:
        replay[t]["Discs"] = 61
    if missing == "late":
        replay[840000]["Discs"] = 54
    elif missing == "final":
        replay[1000000]["Discs"] = 59
    else:
        replay[1000000]["A"] = 84
    assert not Q.decisions(trial, replay, {})[1]["added"]
