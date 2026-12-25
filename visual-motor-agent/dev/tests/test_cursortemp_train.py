"""Task 00441. Boundaries and causal scheduling of the five command probabilities."""
import numpy as np
import pytest

from cursortemp_train import ARMS, COMMANDS, Sampler, draw


def test_softmax_normalizes_and_uses_command_order():
    # The first four entries have weight 1, the last weight 4.
    scores = np.log([1, 1, 1, 1, 4.])*.05
    assert "".join(draw(scores, .05, (i+.5)/8) for i in range(8)) == "UDLRCCCC"
    assert draw(scores, .05, np.nextafter(1., 0.)) == "C"
    assert draw(scores+10, .05, .65) == "C"
    assert draw(np.zeros(5), .03, .2) == "D"


def test_adaptive_does_not_leak_across_goals():
    repeats = [False, True, True, True, False, False, True, True, False, True, False]
    expected = [.01, .03, .05, .05, .04, .03, .05, .01, .01, .03, .02]
    policy = Sampler("Adaptive", len(repeats))
    for i, r in enumerate(repeats):
        policy.choose(i, np.zeros((4, 5, 8, 8)), np.zeros(5), "C", i in (0, 7), r)
    np.testing.assert_array_equal(policy.temperature, expected)


@pytest.mark.parametrize("arm", ARMS)
def test_shared_draws_and_familiarity_before_sampling(arm):
    policy = Sampler(arm, 10)
    np.testing.assert_array_equal(policy.uniform, np.random.default_rng(44101).random(10))
    patches = np.zeros((4, 5, 8, 8))
    patches[:, 4] = .5
    for i in range(10):
        assert policy.choose(i, patches, [.0, .0, .0, .0, .5], "?", i == 0, i % 2) == (
            COMMANDS[int(policy.uniform[i]*5)])
    assert (policy.greedy == b"?").all()
    if arm != "Adaptive":
        assert (policy.temperature == {"Low": .03, "Medium": .05}[arm]).all()


def test_repeat_greedy_until_a_return_and_greedy_immediately_after_escape():
    policy = Sampler("Repeat", 8)
    patches = np.zeros((4, 5, 8, 8))
    patches[:, 4] = .5
    patches[:, 2] = .0001
    # Penalty suppresses the brightest square and leaves Left slightly ahead.
    penalty = np.array([0., 0., 0., 0., .5])
    policy.uniform.fill(.75)
    repeats = [False, False, True, True, False, True, True, False]
    moves = [policy.choose(i, patches, penalty, "L", i in (0, 6), r)
             for i, r in enumerate(repeats)]
    np.testing.assert_array_equal(policy.temperature, [0, 0, .05, .05, 0, .05, 0, 0])
    assert "".join(moves) == "LLRRLRLL"
    assert (policy.greedy == b"L").all()


def test_repeat_uses_the_draw_for_this_decision_including_after_idle_turns():
    policy = Sampler("Repeat", 10)
    control = Sampler("Medium", 10)
    for i in range(10):
        args = i, np.zeros((4, 5, 8, 8)), np.zeros(5), "?", i == 0, i in (3, 7)
        actual, sampled = policy.choose(*args), control.choose(*args)
        assert actual == (sampled if i in (3, 7) else "?")
    np.testing.assert_array_equal(policy.uniform, control.uniform)
