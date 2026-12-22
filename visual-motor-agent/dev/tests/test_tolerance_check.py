"""Task 00340. Lower the adaptive cutoff in the spare trial only."""
import numpy as np
import pytest

import bound_check as B


def opening():
    return dict(sums=np.array([[[32., 0.], [24., 0.], [32., 0.]]]),
                counts=np.full((1, 3), 32), high=np.array([[0, 32, 0]]),
                chosen=np.full(31, 2, np.uint8))


def test_tolerance_permitted_only_for_the_spare_trial():
    B.validate_tolerance(("Fixed", "Radius"), 0.)
    B.validate_tolerance(("Spare",), 0.)
    B.validate_tolerance(("Spare",), .05)
    for arms in (("Fixed",), ("Radius",), ("Fixed", "Spare")):
        with pytest.raises(ValueError):
            B.validate_tolerance(arms, .05)
    for v in (-.05, .01, .1, float("nan")):
        with pytest.raises(ValueError):
            B.validate_tolerance(("Spare",), v)


def test_only_a_mature_unfamiliar_center_can_relax_and_never_below_point_five():
    x = np.array([.71, np.sqrt(1-.71**2)])
    def read(n, length, high, tolerance):
        centers = np.array([[n*length, 0.]])
        return B.admit(x, high, centers, np.array([n]), np.array([n*high]),
                       255, True, tolerance=tolerance)
    assert read(32, .75, True, 0.)[0] == 255
    writer, _, threshold = read(32, .75, True, .05)
    assert writer == 0 and threshold == pytest.approx(.70)
    assert read(32, .53, True, .05)[2] == .5
    assert read(31, .75, True, .05)[2] == .5
    assert read(32, .75, False, .05)[2] == .5


def test_relaxation_changes_the_opening_writer_before_the_spare_is_recruited():
    keys = np.tile([.71, np.sqrt(1-.71**2)], (32, 1))
    args = keys, np.ones(32, bool), opening(), (0, 32), "Spare"
    default = B.route(*args)
    explicit = B.route(*args, tolerance=0.)
    for k in default:
        np.testing.assert_array_equal(default[k], explicit[k], strict=True)
    assert np.all(default["chosen"] == 3) and default["counts"][-1, 3] == 1
    relaxed = B.route(*args, tolerance=.05)
    assert relaxed["chosen"][0] == 1 and not relaxed["requests"][0]


def test_new_center_matures_on_32nd_committed_key_after_31_provisional_ticks():
    x = np.tile([0., 1.], (64, 1))
    x[-1] = [np.sqrt(1-.98**2), .98]
    args = x, np.ones(64, bool), opening(), (0, 31, 32, 63, 64), "Spare"
    old = B.route(*args)
    relaxed = B.route(*args, tolerance=.05)
    np.testing.assert_array_equal(relaxed["counts"][:, 3], [0, 0, 1, 32, 33])
    np.testing.assert_array_equal(relaxed["chosen"][:-1], old["chosen"][:-1])
    assert old["chosen"][-1] == 255 and old["threshold"][-1] == 1.
    assert relaxed["chosen"][-1] == 3 and relaxed["threshold"][-1] == .95
    assert relaxed["threshold"][-2] == .5
    writes = B.Q.writes(opening()["chosen"], relaxed["chosen"], 4)
    assert (writes[:31] == 4).all() and (writes[31:] == 3).all()
