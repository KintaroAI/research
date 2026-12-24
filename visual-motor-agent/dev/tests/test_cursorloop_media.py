"""Synthetic checks for episode memory, decision timing and display transforms."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cursorloop_media as media


def test_resume_includes_the_last_unfinished_episode(monkeypatch):
    monkeypatch.setattr(media, "START", 4)
    prior = dict(reset=np.array([True, True, False, False]),
                 before=np.array([[4, 7], [0, 1], [1, 1], [1, 7]]),
                 actions=np.array(list("RRCD"), "S1"))
    episode = media.resume(prior)
    assert (episode.number, episode.origin, episode.leg, episode.turn) == (2, (0, 1), 2, 1)
    assert episode.inhibited((4, 7)) == "" and episode.inhibited((0, 1)) == "R"


def test_exact_tie_stays_a_tie_and_exhaustion_clears_inhibition():
    episode = media.Episode(1)
    b = (0, 3)
    for c in "U?LR":
        episode.remember(b, c)
    blocked = episode.inhibited(b)
    assert blocked == "ULR"
    assert media.select("?", [1]*5, blocked) == "?"
    assert media.select("R", [0, 1, 0, 2, 1], blocked) == "D"
    for c in "DC":
        episode.remember(b, c)
    assert episode.inhibited(b) == ""
    episode.remember(b, "L")
    assert episode.inhibited(b) == "L"


def test_live_cards_show_the_actual_override_and_update(monkeypatch):
    monkeypatch.setattr(media, "END", media.START+3)
    signals = np.zeros((3, 4, 5, 8, 8), np.float32)
    signals[:, :, 0] = .8
    signals[:, :, 3] = .7
    data = dict(before=np.array([[0, 3], [0, 3], [1, 3]]), after=np.array([[0, 3], [1, 3], [1, 3]]),
                actions=np.array(list("URU"), "S1"), proposed=np.array(list("UUU"), "S1"),
                reset=[True, False, False], repeated=[True, False, True], update=[False, True, False],
                squares=signals, errors=np.zeros((3, 3)))
    rows = media.live_rows(data, "Both", media.Episode(0))
    assert [r["block"] for r in rows] == ["", "U", ""]
    assert [r["update"] for r in rows] == [False, True, False]
    assert (rows[1]["p"], rows[1]["a"], media.event(rows[1])) == ("U", "R", "New board")
    assert media.status(rows[1:]) == "Same episode start   /   Different boards now"


def test_video_windows_keep_the_first_override_in_view():
    clips = media.stories({"Escape": [dict(p="R", a="R")]*31 + [dict(p="R", a="U")]})
    assert all(lo <= media.EVENT <= hi for _, _, _, lo, hi in clips[:3])
    assert clips[-1][1:3] == ("Stuck", "Escape")
    assert clips[-1][3] <= media.START+32 <= clips[-1][4]
    assert media.measured(None) == "—"
    assert media.measured(.01) == "10.000"
