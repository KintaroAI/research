import numpy as np

from cursorrepeat_choices import choices, compare


def test_compares_on_fixed_histories_and_clears_after_timeout():
    # Identical scores every turn, with only the first temperature increase
    # changing the selected action. Both rules return to their initial state
    # on the reset, independent of the previous outcome.
    x = np.zeros((4, 1, 5, 1, 1))
    x[:, 0, 0] = .06
    data = dict(squares=x, familiarity=np.zeros((4, 5)), reset=np.array([1, 0, 0, 1], bool),
                credit=np.zeros((4, 3)), repeated=np.ones(4, bool), uniform=np.full(4, .55),
                actions=np.array(list("UUDU"), "S1"))
    assert compare(data, "Adaptive") == dict(total=1, after_repeat=1, off_repeat=0, n=4)


def test_zero_temperature_preserves_ties_and_skips_sampling():
    result = choices(np.zeros((2, 5)), np.array([0., .05]), np.array([.65, .65]))
    np.testing.assert_array_equal(result, np.array([b"?", b"R"]))
