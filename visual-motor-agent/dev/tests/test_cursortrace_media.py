"""Check assigned shares, selection rules and shared comparison controls."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cursortrace_media as media


def row(old, new, turn, action="Moved", goal=1):
    return dict(b=[old], z=[new], result=action, turn=turn, goal=goal)


def test_move_shares_decay_through_an_intervening_collision():
    rows = [row(0, 1, 1), row(1, 1, 2, "Collision"), row(1, 2, 3),
            row(2, 2, 4, "Clicked"), row(2, 3, 1, goal=2)]
    gain = .5/(1+.75**2)
    credit = np.array([[1, 0, 0], [0, 0, 0], [1, 0, 0], [0, 1, gain], [1, 0, 0]], np.float32)
    media.shares(rows, credit, True)
    values = [r.get("share", 0) for r in rows]
    assert values == [.36, 0, .64, 0, 0]
    for i, j in ((1, 0), (2, 1), (3, 2)):
        wrong = credit.copy()
        wrong[i, j] += 1
        with pytest.raises(AssertionError):
            media.shares(rows, wrong, True)


def test_timeout_and_mean_rate_keep_movements_uncredited():
    rows = [row(0, 1, 12), row(3, 4, 1, goal=2), row(4, 4, 2, "Clicked", 2)]
    flags = np.array([[1, 1, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    media.shares(rows, flags, False)
    assert all("share" not in r for r in rows)
    flags[-1, 2] = .5
    media.shares(rows, flags, True)
    assert [r.get("share", 0) for r in rows] == [0, 1, 0]


def test_selected_games_ignore_other_conditions():
    frozen = {a: {media.END: dict(block=[dict(h=[0]) for _ in range(360)])} for a in media.ARMS}
    a, b, c, d = [r[media.END]["block"] for r in frozen.values()]
    c[72]["h"], d[78]["h"], b[216]["h"] = [9], [3], [7]
    assert media.examples(frozen) == [0]
    a[77]["h"], b[91]["h"], a[92]["h"] = [8], [6], [8]
    assert media.examples(frozen) == [5, 19]


def test_template_offers_live_and_frozen_comparisons():
    src = media.template()
    assert src.count("__DATA__") == 1 and "<!-- " not in src
    assert src.count('class="cluster pickers"') == 2
    assert "VM 00425" in src
    for k in ("liveNav", "testNav", "matched", "commands", "checks", "motion", "segments"):
        assert src.count(f'id="{k}"') == 1
