import pytest

from command_motion import acquired


def test_ball_threshold_uses_both_controls_and_unrounded_counts():
    assert not acquired(6, 0, 106, 1005)
    assert acquired(6, 0, 107, 1005)
    assert not acquired(6, 9, 109, 1005)
    assert acquired(6, 9, 110, 1005)
    assert acquired(10, 0, 110, 1000)
    with pytest.raises(ValueError):
        acquired(0, 5, 1006, 1005)
