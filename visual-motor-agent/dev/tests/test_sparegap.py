import numpy as np
import pytest

from sparegap import Alarm, reconstruct


def errors(*xs):
    return np.stack((np.asarray(xs, np.float32), np.zeros(5, np.float32)), axis=1)


@pytest.mark.parametrize("arm", ("Fresh", "Half"))
def test_strict_unused_margin_and_trained_challenger(arm):
    router = Alarm(arm)
    assert router.observe(errors(1, 2, 3, 4, 5)) == 0
    assert router.observe(errors(10, 9, 13, 14, 15)) == 0
    assert router.observe(errors(10, 8, 13, 14, 15)) == 1
    assert router.observe(errors(7, 10, 13, 14, 15)) == (0 if arm == "Fresh" else 1)


@pytest.mark.parametrize("arm", ("Fresh", "Half"))
def test_alarm_survives_and_scalar_reconstruction_matches(arm):
    x = np.random.default_rng(31).random((400, 5, 2), dtype=np.float32)
    x[:32] = errors(1, 2, 3, 4, 5)
    x[32] = errors(8, 9, 10, 11, 12)
    router = Alarm(arm)
    selected = [router.observe(row) for row in x]
    picks, events = reconstruct(arm, x)
    assert selected[32] == 1
    assert events[0]["decision"] == 16024
    np.testing.assert_array_equal(picks, selected)
