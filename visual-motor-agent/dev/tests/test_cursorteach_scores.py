"""Task 00444. Check window boundaries, loss reductions and teacher drift."""
import numpy as np
import pytest

from cursorteach_scores import LEARNERS, PAIRS, disagreement, distances, exposure


def test_both_no_teacher_comparisons_and_three_mechanism_checks():
    assert LEARNERS == ("Control", "Frozen", "Slow", "Reward")
    assert len(PAIRS) == 9
    assert set(PAIRS) == {(name, ref) for name in ("Frozen", "Slow", "Reward")
                          for ref in ("Constant", "Control")} | {
        ("Control", "Constant"), ("Slow", "Frozen"), ("Reward", "Slow")}


def test_success_windows_renew_after_click_and_end_at_last_decision():
    hit = np.zeros(11, bool)
    hit[[1, 3, 10]] = True
    wrong = np.zeros_like(hit)
    wrong[[4, 8]] = True
    penalty = np.array([1.] + [.1]*6 + [1.]*3 + [.1], np.float32)
    actual = exposure("Reward", hit, wrong, penalty)
    assert actual == dict(base=4, reduced=7, triggers=3, renewals=1, following=4,
                          wrong_click=1, fraction=7/11, mean_penalty=4.7/11)


def test_adjacent_windows_and_no_success():
    hit = np.array([True, False, False, False]*2)
    row = exposure("Reward", hit, ~hit, np.full(len(hit), .1, np.float32))
    assert row["renewals"] == 0
    assert row["following"] == row["wrong_click"] == 6
    row = exposure("Reward", np.zeros(3, bool), np.ones(3, bool), np.ones(3, np.float32))
    assert row["reduced"] == 0 and row["mean_penalty"] == 1.


@pytest.mark.parametrize("arm", ("Constant", "Control", "Frozen", "Slow"))
def test_no_reward_trigger_for_other_arms(arm):
    hit = np.array([False, True, False])
    penalty = None if arm in ("Constant", "Control") else np.ones(len(hit), np.float32)
    row = exposure(arm, hit, ~hit, penalty)
    assert row["triggers"] == row["reduced"] == 0
    assert row["mean_penalty"] == (None if penalty is None else 1.)


@pytest.mark.parametrize("bad", (np.array([1., .1, .1, .1, .1], np.float32),
                                  np.array([.1, .1, .1, .1, 1.]),
                                  np.full(5, .1, np.float32)))
def test_reject_late_wrong_precision_and_wrong_duration(bad):
    hit = np.array([True, False, False, False, False])
    with pytest.raises(AssertionError):
        exposure("Reward", hit, ~hit, bad)


def test_missing_or_mismatched_teacher_and_overlapping_clicks():
    hit = np.array([True, False])
    with pytest.raises(ValueError, match="Missing or unexpected"):
        exposure("Slow", hit, ~hit, None)
    for name in ("Constant", "Control"):
        with pytest.raises(ValueError, match="Missing or unexpected"):
            exposure(name, hit, ~hit, np.ones(2, np.float32))
    with pytest.raises(ValueError, match="Inconsistent click"):
        exposure("Frozen", hit, hit, np.ones(2, np.float32))


def test_disagreement_counts_observed_error_once_and_penalty_before_averaging():
    loss = np.array([[0., 0.], [0., .25], [.5, 0.], [.25, .25]], np.float32)
    errors = np.array([[.25, .5, 1.]]*4, np.float32)
    penalty = np.array([1., .1, .1, 1.], np.float32)
    row = disagreement(loss, penalty, errors, interval=2)
    assert row["all"] == dict(start=1, end=4, latent=.1875, pixel=.125, disagreement=.3125,
                              weighted=pytest.approx(.14375), observed=.75, reduced=2)
    first, last = row["intervals"]
    assert first["weighted"] == pytest.approx(.0125)
    assert (last["start"], last["end"], last["disagreement"], last["reduced"]) == (3, 4, .5, 1)


def test_disagreement_rejects_invalid_loss_and_incomplete_interval():
    loss = np.zeros((2, 2), np.float32)
    errors = np.zeros((2, 3), np.float32)
    penalty = np.ones(2, np.float32)
    with pytest.raises(ValueError, match="Incomplete"):
        disagreement(loss, penalty, errors)
    loss[0, 1] = np.nan
    with pytest.raises(ValueError, match="Invalid prediction"):
        disagreement(loss, penalty, errors, interval=2)


def test_drift_uses_one_shared_norm_and_the_actual_teacher():
    start = np.array([3, 4], np.float32)
    student = np.array([3, 9], np.float32)
    teacher = np.array([0, 4], np.float32)
    assert distances(start, student, teacher) == dict(student=1., teacher=.6, gap=np.sqrt(34)/5)
    assert distances(start, student, start) == dict(student=1., teacher=0., gap=1.)
