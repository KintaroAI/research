"""Compare the two independent simulations of the additional assisted checks."""
import numpy as np

import cursorfade_playback as playback
import square_world as world


def test_bottom_right_wall_and_aligned_check():
    starts = np.array([[35, 9, 8], [4, 4, -1]], np.int16)
    lights = playback.feedback(2)

    def predict(frames):
        y = np.zeros((len(frames), 8, 64, 64), np.uint8)
        y[:, :4, 4:12, 38:46] = 108
        y[:, :4, 4:12, 8:16] = 44
        if len(frames) == 2:
            y[1, :4, 4:12, 48:56] = 123
        return y

    trial = playback.assisted(starts, predict, lights)
    changes = playback.verify(trial, lights)
    assert trial["actions"][0, :2].tolist() == [b"R", b"U"]
    assert changes[0, 1] and not changes[0, 0]
    assert trial["boards"][0, :3, 0].tolist() == [35, 35, 29]
    assert trial["hit"][1].tolist() == [1, 0]
    assert world.read(trial["squares"][0, :2]).tolist() == ["R", "R"]


def test_counts_gains_losses_and_affected_starts():
    old = np.array([[3, 4], [0, 0], [3, 0]])
    new = np.array([[0, 0], [4, 6], [3, 7]])
    diff = np.array([[True, False], [True, True], [True, False]])
    z = playback.compare(old, new, diff)
    assert z["first"] == dict(off=2, on=2, gained=1, lost=1)
    assert z["both"] == dict(off=1, on=2, gained=2, lost=1)
    assert (z["turns"], z["starts"]) == (4, 3)
