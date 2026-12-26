"""Original forecasts remain aligned to their rolling histories across refreshes and stream end."""
import numpy as np
import pytest

from eight import frame
from eight_live import horizons, score


def sample():
    states = np.array([(0, 1, 6), (1, 1, 6), (1, 4, 8), (2, 4, 8), (2, 4, 8),
                       (2, 7, 6), (3, 7, 6)], np.uint8)
    return dict(before=states[:-1], after=states[1:], actions=np.array([3, 4, 3, 0, 0, 3], np.int8),
                hit=np.array([False, True, False, False, False, False]),
                timeout=np.array([False, False, False, False, True, False]))


def test_command_includes_refresh_and_board_excludes_it():
    data = sample()
    index = np.minimum(np.arange(6)[:, None] + np.arange(8), 5)
    real = data["after"][index]
    actions = data["actions"][index]
    good = horizons(data, actions, real)
    assert good["commands"] == good["agreed"] == [6, 3, 1, 0, 0, 0, 0, 0]
    assert good["boards"] == good["joint_prefix"] == [4, 1, 0, 0, 0, 0, 0, 0]
    assert good["copy"] == [1, 0, 0, 0, 0, 0, 0, 0]
    assert good["changed"] == good["exact_changed"] == [3, 1, 0, 0, 0, 0, 0, 0]
    real[2, 0] = (1, 4, 8)
    actions[0, 1] = 0
    broken = horizons(data, actions, real)
    assert broken["agreed"][:3] == [6, 2, 1]
    assert broken["joint"][:2] == [3, 1]
    assert broken["joint_prefix"][:2] == [3, 0]


def test_brightest_ties_and_issued_action_identity():
    data = sample()
    forecasts = np.zeros((6, 8, 64, 64), np.uint8)
    lights = np.full((8, 8), 225, np.uint8)
    for j, (s, a) in enumerate(zip(data["after"], data["actions"], strict=True)):
        forecasts[j, 0] = frame(s, a, lights)
    forecasts[3, 0, 4:12, 18:26] = 225
    result = score(data, forecasts)
    assert result["ties"] == result["unchanged"] == result["timeouts"] == result["clicks"] == 1
    assert result["commands"] == dict(U=2, D=0, L=0, R=3, C=1)
    assert result["by_1000"][0]["through_tick"] == 6
    assert result["horizons"]["exact"][0] == 4
    forecasts[3, 0, 4:12, 18:26] = 226
    with pytest.raises(AssertionError):
        score(data, forecasts)


def test_stream_end_without_refresh():
    states = np.array([[i, 1, 6] for i in range(10)], np.uint8)
    data = dict(before=states[:-1], after=states[1:], actions=np.full(9, 3, np.int8),
                hit=np.zeros(9, bool), timeout=np.zeros(9, bool))
    idx = np.minimum(np.arange(9)[:, None] + np.arange(8), 8)
    assert horizons(data, data["actions"][idx], data["after"][idx])["joint_prefix"] == list(range(9, 1, -1))
