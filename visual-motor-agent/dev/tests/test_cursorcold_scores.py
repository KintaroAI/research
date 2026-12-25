import numpy as np
import pytest

import cursorcold_scores as study


def streams():
    n = 100000
    hits, wrong = np.zeros((2, n), bool)
    hits[[3, 5, -1]] = True
    wrong[6] = True
    logs = dict(errors=np.zeros((n, 3), np.float32),
                teacher_loss=np.full((n, 2), .5, np.float32),
                penalty=np.full(n, .571546, np.float32))
    return logs, hits, wrong


def test_ramp_once_then_constant_and_no_discounts():
    logs, hit, wrong = streams()
    for name, demos in (("Mean", True), ("Mean", False), ("Ramp", False)):
        counts, _ = study.schedule(name, demos, logs, hit, wrong)
        assert counts["mean_penalty"] == .571546
    logs["penalty"][:20000] = np.linspace(0., .571546, 20000, dtype=np.float32)
    counts, teacher = study.schedule("Ramp", True, logs, hit, wrong)
    assert counts["mean_penalty"] == pytest.approx(.9*.571546)
    assert teacher["all"]["weighted"] == pytest.approx(counts["mean_penalty"])
    assert teacher["all"]["reduced"] == counts["reduced"] == 0
    assert all(row["reduced"] == 0 for row in teacher["intervals"])
    with pytest.raises(AssertionError):
        study.schedule("Ramp", False, logs, hit, wrong)
    logs["penalty"][19999] = logs["penalty"][19998]
    with pytest.raises(AssertionError):
        study.schedule("Ramp", True, logs, hit, wrong)


def test_reward_checks_union_and_control_has_no_teacher():
    logs, hit, wrong = streams()
    counts, teacher = study.schedule("Control", True, {"errors": logs["errors"]}, hit, wrong)
    assert counts["mean_penalty"] is teacher is None
    with pytest.raises(ValueError):
        study.schedule("Control", True, logs, hit, wrong)
    logs["penalty"].fill(1.)
    logs["penalty"][3:9] = logs["penalty"][-1] = .1
    counts, teacher = study.schedule("Reward", False, logs, hit, wrong)
    assert counts["reduced"] == teacher["all"]["reduced"] == 7
    assert counts["triggers"] == 3 and counts["following"] == 4
    assert counts["renewals"] == counts["wrong_click"] == 1
    logs["penalty"][8] = 1.
    with pytest.raises(AssertionError):
        study.schedule("Reward", False, logs, hit, wrong)


def test_first_double_click_crossing_is_sampled_separately():
    scores = {str(t): dict(held=dict(hit=144 if t >= 500 else 0, second=143 if t else 0))
              for t in study.TICKS}
    assert study.acquisition(scores) == dict(first_144=None, first_144_single=500)
    scores["6000"]["held"]["second"] = 144
    assert study.acquisition(scores)["first_144"] == 6000


def test_retention_tracks_layouts_even_when_win_count_does_not_change():
    checks = dict(zip(("0", "50000", "75000", "100000"),
                      np.array([[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 1, 1], [1, 0, 1, 0]], bool),
                      strict=True))
    row = study.retention(checks)
    assert row["initial"] == 2
    assert row["checks"]["0"]["retained"] == 2
    assert row["all_three"] == row["checks"]["100000"] == dict(
        retained=1, acquired=1, lost=1, acquired_ids=[3], lost_ids=[2])
    assert row["any_check"] == row["checks"]["75000"] == dict(
        retained=2, acquired=2, lost=0, acquired_ids=[3, 4], lost_ids=[])


def test_weight_drift_keeps_gap_through_switch(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "TICKS", (0,))
    before, after = tmp_path/"previous", tmp_path/"current"
    for kind, value in (("weights", 10.), ("teacher", 8.)):
        for root, tick in ((before, 100000), (after, 0)):
            (root/kind).mkdir(parents=True)
            np.save(root/kind/f"{tick}.npy", np.array([value], np.float32))
    initial = np.array([4.], np.float32)
    assert study.drift(after, initial, before)["0"] == dict(student=1.5, teacher=1., gap=.5)
    np.save(after/"teacher/0.npy", np.array([10.], np.float32))
    with pytest.raises(AssertionError):
        study.drift(after, initial, before)


def test_end_to_end_decision_allows_different_play_starts_requires_both_late_tests():
    def arm(start, hits, block, empty):
        scores = {t: dict(block=dict(hit=block), held=dict(second=empty), axial=dict(hit=10),
                          paired=dict(three=18)) for t in study.LATE}
        return dict(practice={"0": {}}, live=dict(all=dict(hits=hits, goals=100)),
                    scores={"0": start, **scores})

    arms = {name: arm(i, 45, 100, 153) for i, name in enumerate(study.ARMS)}
    arms["Ramp"] = arm(2, 50, 118, 144)
    result = study.decisions(arms)
    assert len(result) == 12
    test = result["Ramp_vs_Mean"]
    assert test["live"] and test["live_gain_pp"] == 5 and test["guarded_inference"]
    assert test["floors"]["Ramp"] == dict(retained=True, anticipates=True)
    assert result["Mean_vs_Ramp"]["live_gain_pp"] == -5
    arms["Ramp"]["scores"]["75000"]["held"]["second"] -= 1
    test = study.decisions(arms)["Ramp_vs_Mean"]
    assert not test["guarded_inference"] and not test["floors"]["Ramp"]["retained"]
    arms["Ramp"]["practice"]["0"] = dict(changed=True)
    with pytest.raises(ValueError, match="Unequal"):
        study.decisions(arms)
