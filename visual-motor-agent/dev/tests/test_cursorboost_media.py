"""Check the displayed pulse, example selection and shared playback controls."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cursorboost_media as media


def test_pulse_includes_hit_renews_and_expires():
    rows = [dict(result=r) for r in ("Missed click", "Clicked", "On target", "Clicked", "Collision",
                                     "Missed click", "Board edge", "On target")]
    rates = np.array([3, 4.5, 4.5, 4.5, 4.5, 4.5, 4.5, 3], np.float32)*np.float32(1e-6)
    assert media.phases(rows, rates) == 6
    assert [r["pulse"] for r in rows] == [0, 1, 2, 1, 2, 3, 4, 0]
    for i in (0, 1, 6, 7):
        wrong = rates.copy()
        wrong[i] *= 2
        with pytest.raises(ValueError, match="learning rate"):
            media.phases(rows, wrong)


def test_shortcuts_show_first_difference_each_way_within_detours_only():
    rows = {a: {media.END: dict(block=[dict(h=[0]) for _ in range(360)])} for a in media.ARMS}
    left, right = [r[media.END]["block"] for r in rows.values()]
    left[71]["h"] = right[216]["h"] = [3]
    left[72]["h"] = right[72]["h"] = [5]
    assert media.examples(rows) == [0]
    right[74]["h"] = right[75]["h"] = [9]
    assert media.examples(rows) == [2]
    left[215]["h"] = [12]
    assert media.examples(rows) == [2, 143]
    assert media.examples(dict(zip(media.ARMS, reversed(rows.values())))) == [2, 143]


def test_shared_board_controls_use_the_new_conditions():
    source = media.template()
    assert source.count("__DATA__") == 1
    for field in ("liveNav", "testNav", "streams", "tests", "matched", "checks", "commands", "segments"):
        assert source.count(f'id="{field}"') == 1
    assert "<!-- " not in source and "vm422" not in source
    assert "Explorer" not in source and "VM 00424" in source
