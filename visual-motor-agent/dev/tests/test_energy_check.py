"""Independent checks of the training audit at policy boundaries."""
import numpy as np
import pytest

import energy_check as K


def errors(n, row=(1, 10)):
    return np.tile(np.asarray(row, np.int64), (n + 12000, 8, 1))


def test_fatigue_applies_to_every_example_and_resets_after_withdrawal():
    x = errors(36, (1_000_000_000, 2_000_000_000))
    x[33:] = [1_000_000_000, 1_990_000_000]
    raw, choice, actions, _ = K.reconstruct("A", x)
    # Weighted tie on row 32. Then all eight, none, then all switch.
    assert not raw.any() and not actions.any()
    assert np.flatnonzero(choice.any(1)).tolist() == [33, 35]
    assert choice[[33, 35]].all()


def test_hunger_has_100_opportunities_and_cuts_off_at_withdrawal():
    x = errors(1110)
    x[550:, 1:] = [10, 1]  # Replay never resets a losing streak on the fresh windows.
    raw, choice, actions, counts = K.reconstruct("B", x)
    assert counts == {"hunger": 2, "surprise": 0}
    assert np.flatnonzero(actions).tolist() == [*range(500, 600), *range(1100, 1110)]
    np.testing.assert_array_equal(choice[:, 0], actions)
    np.testing.assert_array_equal(choice[:, 1:], raw[:, 1:])


def test_hunger_stops_on_the_first_raw_win_even_if_fatigue_disagrees():
    x = errors(510)
    x[478:501, 1:] = [10, 1]  # B wins 7/8 and accumulates debt but still loses newest.
    x[501] = [101, 100]
    raw, choice, actions, _ = K.reconstruct("D", x)
    assert actions[500:503].tolist() == [1, 4, 0]
    assert raw[501].all() and choice[501].tolist() == [1] + [0]*7
    x[500, 0] = [10, 1]
    _, _, actions, _ = K.reconstruct("D", x)
    assert actions[500:503].tolist() == [4, 0, 0]


@pytest.mark.parametrize("idle", [0, 1])
def test_veto_rechecked_on_preceding_700_draws_and_inclusive(idle):
    x = errors(510)
    x[400:410, 1:] = [10, 1]
    if idle == 0:
        x = x[:, :, ::-1]
    raw, choice, actions, _ = K.reconstruct("E", x)
    assert actions[500:502].tolist() == [5, 1]
    assert raw[501, 0] != idle and choice[501, 0] == idle


def test_surprise_needs_100_misses_and_strictly_more_than_twice_the_prior_mean():
    x = errors(210, (1000, 10000))
    x[100, 0, 0] = 2000
    x[101, 0, 0] = 2021  # Prior mean 1010, would fail if current window entered the average.
    x[104, 0] = [10, 1]
    _, _, actions, bursts = K.reconstruct("F", x)
    assert bursts == {"hunger": 0, "surprise": 1}
    assert actions[99:106].tolist() == [0, 0, 2, 2, 2, 4, 0]


def test_joint_deliveries_count_toward_both_clocks_and_raw_ties_stay_separate():
    origins = K.C.replay(2, 24000)
    x = errors(len(origins)-12000, (1, 1))
    choice = np.zeros_like(origins, np.int8)
    action = np.zeros(len(choice), np.uint8)
    choice[:500] = 2
    action[:500] = 3
    report = K.summarize("Warm", "C", 2, origins, x, choice, action)
    assert report["raw"]["monopoly"] and not report["raw"]["specialized"]
    assert report["actions"]["joint"] == 500
    early = report["before"]["replay"]
    assert early["raw_a"] == early["n"] == early["ties"] == early["a"]
    assert early["both"] == early["b"] == 3500 and early["changed"] == 0
    assert report["after"]["newest"]["b"] == 0
    clocks = K.clock_rows(choice)
    assert [(clocks == k).any(axis=1).sum() for k in (0, 1)] == [len(choice), 500]
    action[400] = 0
    with pytest.raises(AssertionError, match="Intervention"):
        K.summarize("Warm", "C", 2, origins, x, choice, action)
    action[400] = 3
    choice[-1, 2] = 1
    with pytest.raises(AssertionError, match="Assignment"):
        K.summarize("Warm", "C", 2, origins, x, choice, action)
