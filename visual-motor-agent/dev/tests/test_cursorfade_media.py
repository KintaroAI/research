"""Synthetic checks of levels, changed commands, and archive selection."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cursorfade_media as media


def test_familiarity_can_reduce_a_score_without_changing_the_winner():
    means = np.array([[0., .3, 0., .6, .05]]*3)
    familiarity = np.zeros_like(means)
    familiarity[:, 3] = [0., 1., 2.]
    raw, faded = np.array(list("RRR"), "S1"), np.array(list("RRD"), "S1")
    media.verify_commands(means, familiarity, faded, raw, .18)
    media.verify_commands(means, familiarity, raw, raw, 0.)
    with pytest.raises(AssertionError):
        media.verify_commands(means, familiarity, raw, raw, .18)


def test_full_precision_brightness_and_exact_tie():
    cells = np.zeros((2, 4, 5, 8, 8), np.float32)
    cells[:, :, :2] = .5
    cells[1, 1, 1, 3, 4] += 1e-6
    values = media.brightness(cells)
    assert values.dtype == np.float64
    assert media.winners(values).tolist() == [b"?", b"D"]
    assert media.winners(values.round(3)).tolist() == [b"?", b"?"]


def test_frozen_pair_can_move_without_an_update():
    cells = np.zeros((1, 4, 5, 8, 8), np.float32)
    cells[:, :, 0] = .6
    cells[:, :, 3] = .8
    data = dict(before=np.array([[35, 4]]), after=np.array([[29, 4]]),
                actions=np.array([b"U"]), proposed=np.array([b"R"]),
                reset=[False], repeated=[False], update=[False],
                squares=cells, familiarity=np.array([[0., 0., 0., 1.+2**(-.25), 0.]]), errors=np.zeros((1, 3)))
    ep = media.Episode(1)
    ep.remember((35, 4), "R")
    row, = media.live_rows(data, "Rescue", ep)
    assert (row["p"], row["a"], row["turn"], media.event(row)) == ("R", "U", 2, "New board")
    with pytest.raises(ValueError, match="training condition"):
        media.live_rows(data, "Fade", media.Episode(1))


def test_windows_cover_trigger_and_override_even_when_far_apart():
    absent = dict(first_familiar=None, first_discounted=None, first_override=None)
    d = dict(arms={"Fade": dict(live=absent),
                   "Rescue": dict(live=dict(first_familiar=50004, first_discounted=50006, first_override=55999))})
    clips = media.stories(d)
    assert (clips[0][2], clips[1][3]) == (50001, 150000)
    assert clips[2][2] <= 50006 <= clips[2][3]
    assert clips[3][2] <= 55999 <= clips[3][3] == 56000
