import numpy as np
import pytest

from shift_data import episode
from switch_train import Schedule


def test_same_boards_and_unchanged_blocked_schedule():
    blocked = Schedule("R"*96+"L"*96, (0, 48000, 96000), "Reference")
    alternating = Schedule("RL"*96, (0, 95500, 96000), "Alternate")
    for run in blocked, alternating:
        run.check()
    for i in range(192):
        ref = episode(i)
        np.testing.assert_array_equal(blocked.episode(i), ref)
        pages = alternating.episode(i)
        np.testing.assert_array_equal(pages[:7], ref[:7])
        sign = 1 if i % 2 == 0 else -1
        np.testing.assert_array_equal(pages[7:], np.roll(pages[:-7], sign, axis=-1))
    with pytest.raises(ValueError):
        alternating.episode(192)


@pytest.mark.parametrize("directions,saves", [
    ("RR", (0, 500, 1000)), ("RL", (0, 500, 500)), ("LR", (0, 499, 1000)),
    ("XX", (0, 500, 1000)), ("RLL", (0, 500, 1000)), ("LR", (0, 1000, 500))])
def test_reject_invalid_schedule(directions, saves):
    with pytest.raises(ValueError):
        Schedule(directions, saves, "Test").check()


def test_live_streams_use_the_original_episodes():
    plan = Schedule("RLRL", (0, 1000, 2000), "Two streams", True)
    plan.check()
    sequential = Schedule("RLRL", (0, 1000, 2000), "One stream")
    for i in range(4):
        np.testing.assert_array_equal(plan.episode(i), sequential.episode(i))
    for dirs, times in (("RRLL", (0, 1000, 2000)), ("RLRL", (0, 500, 2000)), ("RLR", (0, 1000, 1500))):
        with pytest.raises(ValueError):
            Schedule(dirs, times, "Invalid", True).check()
