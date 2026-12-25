"""Task 00449. Sample tapes, feedback, uninterrupted games and the point of divergence."""
import numpy as np
import pytest

import cursorblock_check as block
from cursorblock_verify import trajectory
from cursorsoft_pilot import sampled
import cursorsoft_verify as audit
from cursortemp_train import draw
import square_check


def test_sample_draw_at_exact_cdf_boundary_and_extreme_scores():
    scores = np.array([[1., 1., 1., 1., 1.], [0., -1., .001, .99, .91], [1., 1., 0., 0., 0.]])
    u = np.array([.2, np.nextafter(1., 0.), .5])
    expected = np.array([draw(row, .01, x) for row, x in zip(scores, u, strict=True)], "S1")
    np.testing.assert_array_equal(audit.actions(scores, u), expected)
    assert list(expected) == [b"D", b"C", b"D"]


def test_decisions_use_penalized_scores_and_same_random_tape():
    patches = np.full((128, 4, 5, 8, 8), .21, np.float32)
    patches[:, :, 0] = .4
    patches[:, :, 4] = .22
    visits = np.zeros((len(patches), 5))
    visits[:, 0] = 3.
    greedy, mild = (audit.decisions(patches, visits, flag) for flag in (False, True))
    assert (greedy["actions"] == b"C").all()
    assert (mild["proposed"] == b"U").all()
    np.testing.assert_array_equal(mild["greedy"], greedy["actions"])
    np.testing.assert_array_equal(greedy["uniform"], mild["uniform"])
    assert not (mild["actions"] == b"U").any()
    assert (mild["actions"] == b"C").any()
    assert (mild["actions"] != b"C").any()


@pytest.mark.parametrize("visits", [False, True])
def test_pilot_uses_sampled_history_and_checks_draws_after_hit(visits):
    n = 3
    rng = np.random.default_rng(13)
    rows = dict(starts=np.array([[0, 3, 1], [21, 3, 15], [12, 15, 14]], np.int16),
                past=rng.integers(0, 256, (n, 20, 64, 64), np.uint8), lights=block.lights()[:n])
    u = np.random.default_rng(44901).random((n, 12))
    steps = iter("DRRRUC------")

    def predict(history):
        scores = np.full((len(history), 5), .2)
        code = next(steps)
        if code != "-":
            scores[0, "UDLRC".index(code)] = .9
        return scores

    data = sampled(rows, visits, predict, u)
    assert data["hit"][0] == 6
    images = square_check.render()
    samples = []
    audit.tape(rows, data, images, visits, samples)
    assert (samples[0][1] == data["brightness"][0, 0]).all()
    data["uniform"][0, 11] = .3
    with pytest.raises(AssertionError, match="uniform"):
        audit.tape(rows, data, images, visits, [])
    data["uniform"] = np.random.default_rng(44901).random((n, 12))
    data["history_sha256"] = np.array("0"*64)
    with pytest.raises(AssertionError, match="history_sha256"):
        audit.tape(rows, data, images, visits, [])


def test_continuation_keeps_parent_rng_timer_and_visit_state():
    # Repeated unsuccessful clicks ensure a nontrivial penalty at the fork.
    n, split = 39, 17
    original = trajectory(np.tile([0., 0., 0., 0., 1.], (n, 1)), "Ordinary")
    prefix = {k: original[k][:split] for k in audit.PLAY}
    assert not original["reset"][split] and original["familiarity"][split, 4] > 0
    resumed = audit.continuation(prefix, original["actions"][split:])
    for k, value in resumed.items():
        np.testing.assert_array_equal(value, original[k][split:], strict=True)
    prefix["after"][-1] = 255
    with pytest.raises(ValueError, match="parent after"):
        audit.continuation(prefix, original["actions"][split:])


def test_first_different_command_still_requires_same_prediction():
    base = dict(actions=np.full(3, b"D"), greedy=np.full(3, b"D"), squares=np.zeros(3),
                after=np.zeros(3))
    other = {k: x.copy() for k, x in base.items()}
    both = dict(Greedy=base, Mild=other)
    saved = dict(Greedy={0: "a", 1: "b", 2: "c"}, Mild={0: "a", 1: "b", 2: "d"})
    other["actions"][1] = b"R"
    other["after"][1:] = 1
    other["squares"][2] = 1
    audit.paired(both, saved)
    other["squares"][1] = 1
    with pytest.raises(ValueError, match="matched prefix"):
        audit.paired(both, saved)
