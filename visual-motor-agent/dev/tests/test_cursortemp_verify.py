"""Tasks 00441–00442. Sampling boundaries, causal temperature changes and live-record corruption."""
import numpy as np
import pytest

import cursortemp_verify as audit


def test_equal_logits_follow_command_order_and_right_boundaries():
    draws = np.array([0., np.nextafter(.2, 0.), .2, .4, .6000000000000001, .8, .99999])
    index = audit.sample(np.zeros((7, 5)), np.full(7, .03), draws)
    assert audit.CODES[index].tobytes() == b"UUDLRCC"


def test_temperature_changes_draw_without_changing_argmax():
    scores = np.tile([.9, .86, .1, .1, .1], (3, 1))
    assert audit.winner(scores).tobytes() == b"UUU"
    assert audit.sample(scores, np.array([.01, .03, .05]), np.full(3, .75)).tolist() == [0, 0, 1]


def test_adaptive_uses_only_previous_outcome_and_resets_on_success_or_timeout():
    repeated = [True, True, True, False, False, True, False, False, True, True, False]
    clear = [False]*6+[True, False, False, True, False]
    actual = audit.temperatures("Adaptive", repeated, clear)
    assert actual.tolist() == [.01, .03, .05, .05, .04, .03, .05, .01, .01, .03, .01]


def test_repeat_is_greedy_on_new_boards_and_across_attempt_boundaries():
    repeated = [True, True, False, True, True, False, True]
    clear = [False, False, False, True, False, True, False]
    assert audit.temperatures("Repeat", repeated, clear).tolist() == [0., .05, .05, 0., 0., .05, 0.]


def sample(arm="Adaptive"):
    # On the fixed first board, U runs into the top wall. Familiarity suppresses
    # the brighter U on turn two. From the cell below we move left, then right.
    squares = np.zeros((4, 4, 5, 8, 8), np.float32)
    squares[1, :, 0] = .125
    squares[1, :, 1] = .05
    visits = np.zeros((4, 5))
    visits[1, 0] = 1+2**(-.25)
    before = np.array([[4, 24, 6], [4, 24, 6], [10, 24, 6], [9, 24, 6]], np.uint8)
    after = np.vstack((before[1:], before[2]))
    credit = np.zeros((4, 3), np.float32)
    credit[1:, 0] = 1
    temperatures = {"Low": [.03]*4, "Medium": [.05]*4, "Adaptive": [.01, .03, .02, .01]}
    return dict(squares=squares, before=before, after=after, credit=credit,
                uniform=np.random.default_rng(44101).random(4),
                temperature=np.array(temperatures[arm]), familiarity=visits,
                reset=np.array([True, False, False, False]), update=np.ones(4, bool),
                repeated=np.array([True, False, False, True]), rates=np.full(4, 3e-6, np.float32),
                proposed=np.frombuffer(b"?U??", "S1").copy(), greedy=np.frombuffer(b"?D??", "S1").copy(),
                actions=np.frombuffer(b"UDLR", "S1").copy(), errors=np.full((4, 3), .1, np.float32))


@pytest.mark.parametrize("arm", audit.ARMS)
def test_short_play(arm):
    assert not audit.stream(sample(arm), arm, audit.lights(4)).any()


def repeat_sample():
    # The first U hits a wall. On turn two the penalty favors L, but the
    # second draw chooses D. Turns three and four visit new boards.
    data = sample()
    data["squares"][0, :, 0] = .05
    data["squares"][1, :, 2] = .055
    data["squares"][2, :, :2] = .049
    data["squares"][2, :, 2] = .05
    data["squares"][3, :, 3] = .05
    data["temperature"][:] = [0., .05, 0., 0.]
    data["proposed"][:] = list("UULR")
    data["greedy"][:] = list("ULLR")
    return data


def test_repeat_checks_greedy_and_random_turns_without_dividing_by_zero():
    with np.errstate(divide="raise", invalid="raise"):
        assert not audit.stream(repeat_sample(), "Repeat", audit.lights(4)).any()


@pytest.mark.parametrize("field,index,value", [
    ("temperature", 0, .05), ("temperature", 1, 0.), ("temperature", 2, .05),
    ("actions", 1, b"L"), ("actions", 2, b"D"), ("uniform", 2, .99),
])
def test_repeat_rejects_wrong_schedule_command_or_unused_draw(field, index, value):
    data = repeat_sample()
    data[field][index] = value
    with pytest.raises(ValueError):
        audit.stream(data, "Repeat", audit.lights(4))


@pytest.mark.parametrize("field,index,value", [
    ("greedy", 1, b"U"), ("proposed", 1, b"D"), ("actions", 0, b"C"),
    ("temperature", 1, .01), ("uniform", 0, .08), ("familiarity", (1, 0), 1.5),
    ("repeated", 3, False), ("after", (3, 2), 7), ("errors", (2, 1), .05),
    ("update", 1, False), ("credit", (0, 0), 1),
])
def test_reject_changed_live_evidence(field, index, value):
    data = sample()
    data[field][index] = value
    with pytest.raises(ValueError):
        audit.stream(data, "Adaptive", audit.lights(4))


def test_paired_compares_forecast_through_different_move_but_allows_feedback_change():
    reference, data = sample(), sample()
    data["actions"][2] = b"R"
    data["after"][2, 0] = 11
    assert audit.paired(reference, data, (), ()) == 3
    data["squares"][2, 0, 0, 0, 0] = .5
    with pytest.raises(ValueError, match="squares"):
        audit.paired(reference, data, (), ())
