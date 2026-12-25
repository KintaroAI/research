import numpy as np
import pytest

import cursorstretch_scores as study


def test_confirmed_hit_can_be_in_a_different_interval_from_the_collision(monkeypatch):
    # A single blocked attempt begins near the end of block one and ends in block two.
    n = 200000
    monkeypatch.setattr(study, "END", n)
    actions = np.full(n, b"U")
    actions[99999:100004] = np.frombuffer(b"RDRRC", dtype="S1")
    actions[100004:] = b"C"
    before = np.tile(np.array([0, 8, 1], np.uint8), (n, 1))
    before[100001:100004, 0] = [6, 7, 8]
    before[100004:] = [8, 4, 2]
    after = np.vstack((before[1:], before[-1:]))
    reset = np.zeros(n, bool)
    reset[:99997:12] = reset[100016::12] = True
    proposals = actions.copy()
    proposals[100000] = b"R"
    data = dict(actions=actions, before=before, after=after, proposed=proposals, reset=reset,
                repeated=(before == after).all(1), errors=np.zeros((n, 3), np.float32),
                familiarity=np.zeros((n, 5)))
    live = study.live(data)
    a, b = live["blocks"]
    assert (a["goals"], b["goals"]) == (8333, 8334)
    assert a["collisions"] == b["collided"] == b["hits"] == b["recovered"] == 1
    assert a["collided"] == a["hits"] == b["collisions"] == 0
    assert live["all"]["wrong_click"] == 99996
    assert live["first_override"] == 100001
    assert live["responses"] == dict(repeated_proposal=1, overrides=1, redirected=1)
    assert len(live["intervals"]) == 20
    for key in ("hits", "goals", "timeouts", "wrong_click", "collisions", "collided", "recovered"):
        assert live["all"][key] == sum(r[key] for r in live["intervals"]) == a[key]+b[key]


def test_exposure_covers_original_ramp_once_and_live_reward_renewal():
    hits = np.zeros(study.END, bool)
    wrong = hits.copy()
    weights = np.full(study.END, .571546, np.float32)
    weights[:20000] = np.linspace(0, .571546, 20000, dtype=np.float32)
    data = dict(errors=np.zeros((study.END, 3), np.float32),
                teacher_loss=np.ones((study.END, 2), np.float32), penalty=weights)
    counts, teacher = study.schedule("Ramp", True, data, hits, wrong)
    assert len(teacher["intervals"]) == 50
    assert counts["mean_penalty"] == pytest.approx(.98*.571546)
    weights[100000] = 0
    with pytest.raises(AssertionError):
        study.schedule("Ramp", True, data, hits, wrong)
    hits[[99999, 100001, 499999]] = True
    weights[:] = 1.
    weights[99999:100005] = weights[-1] = .1
    counts, teacher = study.schedule("Reward", False, data, hits, wrong)
    assert counts["reduced"] == 7 and counts["renewals"] == 1
    assert [teacher["intervals"][i]["reduced"] for i in (9, 10, 49)] == [1, 5, 1]
    weights[100004] = 1
    with pytest.raises(AssertionError):
        study.schedule("Reward", False, data, hits, wrong)


def test_retention_separates_games_solved_at_every_check_from_relearning():
    checks = {str(t): np.array([1, 1, 1, 0], bool) for t in study.PLAY}
    checks["100000"][:] = [1, 0, 1, 1]
    checks["450000"][:] = [1, 1, 1, 1]
    checks["500000"][:] = [1, 1, 0, 1]
    r = study.retention(checks)
    assert r["initial_ids"] == [1, 2, 3]
    assert r["checks"]["100000"]["always"] == 2
    assert r["checks"]["100000"]["regained"] == 0
    assert r["checks"]["500000"] == dict(retained=2, lost=1, acquired=1, lost_ids=[3],
                                         acquired_ids=[4], always=1, regained=1)
    assert r["first_to_end"]["lost_ids"] == [3] and r["first_to_end"]["gained_ids"] == [2]
    assert r["trend"] == dict(peak_tick=450000, peak=4, end=3, change=0, drop_from_peak=1)
    assert r["all_three"]["retained"] == 2 and r["any_check"]["acquired"] == 1


def test_common_layouts_exclude_unshared_initial_wins_and_new_wins():
    wins = {"0": dict(a={"empty": np.array([1, 1, 1, 0], bool)},
                      b={"empty": np.array([0, 1, 1, 1], bool)}),
            "500000": dict(a={"empty": np.array([1, 1, 0, 1], bool)},
                           b={"empty": np.array([1, 1, 1, 0], bool)})}
    result = study.shared(wins, "a", "b", "empty")
    assert result["initial"] == 2
    assert result["checks"]["500000"] == dict(a=1, b=2, both=1, neither=0)


def test_first_attainment_and_peak_preserve_nonmonotonic_practice():
    rows = {str(t): dict(held=dict(hit=155, second=100)) for t in study.DEMOS}
    rows["175000"]["held"]["second"] = rows["450000"]["held"]["second"] = 144
    assert study.acquisition(rows) == dict(first_144=175000, first_144_single=100000)
    checks = {t: np.arange(180) < row["held"]["second"] for t, row in reversed(rows.items())}
    assert study.trend(checks) == dict(peak_tick=175000, peak=144, end=100, change=0, drop_from_peak=44)


def score(n):
    return dict(held=dict(hit=160, second=144), paired=dict(three=18), block=dict(hit=n),
                axial=dict(hit=10))


def test_comparison_holds_play_age_constant_then_checks_further_play():
    old = dict(scores={"100000": score(50)}, live=dict(all=dict(hits=3, goals=10)))
    new = dict(scores={"100000": score(75), "500000": score(31)},
               live=dict(all=dict(hits=10, goals=20), blocks=[dict(hits=4, goals=10),
                                                             dict(hits=2, goals=10)]))
    row = study.comparison(new, old)
    assert [row[k]["block"] for k in ("prior", "first_block", "whole", "last_block")] == [50, 75, 31, 31]
    assert row["first_vs_prior_pp"] == 10 and row["last_vs_first_pp"] == -20
    assert row["whole"]["hits"] == 10 and row["last_block"]["hits"] == 2


def test_comparisons_use_both_long_checkpoints_and_exact_thresholds():
    def arm(stronger):
        tests = {t: score(118 if stronger else 100) for t in ("450000", "500000")}
        if not stronger:
            for row in tests.values():
                row["held"]["second"] += 9
        return dict(scores=tests, live=dict(all=dict(hits=50 if stronger else 45, goals=100)))
    arms = {n: arm(n == "Mean") for n in study.ARMS}
    data = study.decisions(arms)
    assert len(data) == 12
    row = data["Mean_vs_Control"]
    assert row["live"] and row["live_gain_pp"] == 5 and row["guarded_inference"]
    assert row["floors"]["Mean"] == dict(retained=True, anticipates=True)
    early = arms["Mean"]["scores"]["450000"]
    early["held"]["second"] -= 1
    early["paired"]["three"] -= 1
    row = study.decisions(arms)["Mean_vs_Control"]
    assert row["inference"] and not row["guarded_inference"]
    assert row["floors"]["Mean"] == dict(retained=False, anticipates=False)


def test_weight_distances_reference_initial_draw_and_keep_parent_teacher(tmp_path):
    folder = tmp_path/"Reward"
    for kind, value in (("weights", 8.), ("teacher", 5.)):
        (folder/kind).mkdir(parents=True)
        for path in (folder/kind/"100000.npy", tmp_path/f"{kind}.npy"):
            np.save(path, np.array([value], np.float32))

    def measure():
        return study.drift(folder, (100000,), np.array([4.], np.float32), lambda k: tmp_path/f"{k}.npy")
    assert measure()["100000"] == dict(student=1., teacher=.25, gap=.75)
    np.save(folder/"teacher/100000.npy", np.array([8.], np.float32))
    with pytest.raises(AssertionError):
        measure()
