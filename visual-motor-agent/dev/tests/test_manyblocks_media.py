"""Mapping of models, board counts, lit pairs and altered cells in the vm439 gallery."""
import numpy as np
import pytest

from manyblocks_media import (COUNTS, HALF, PAIRS, PASSES, assess, dashboard, keys,
                              layouts, moments, slot)


def sample():
    cases = np.full((len(COUNTS), PAIRS, 12), -1, np.int16)
    cases[:, :, 0] = 20
    cases[:, :, 1] = 12
    cases[:, -12:, 1] = 20
    for n in COUNTS:
        cases[n, :, 2:2+n] = np.arange(n)
    actions = np.resize(np.array(list("UDLRC"), "S1"), PAIRS)
    return (np.tile(cases.reshape(-1, 12), (2, 1)), np.tile(np.repeat(COUNTS, PAIRS), 2),
            np.r_[np.full(HALF, b"?"), np.tile(actions, len(COUNTS))])


def test_nested_layouts_and_lighting():
    args = sample()
    rows = layouts(*args)
    assert len(rows) == 6*11
    assert {r["action"] for r in rows} == set("UDLRC")
    for pos in range(6):
        for count in COUNTS:
            i = slot(rows, pos, count, False)
            assert slot(rows, pos, count, True) == i+len(rows)
            assert rows[i]["index"] == rows[pos]["index"]+count*PAIRS
            assert rows[i]["start"][2:] == list(range(count))
            assert (rows[i]["start"][0] == rows[i]["start"][1]) == (pos == 5)
    for i, s, k, t, seconds in moments(rows):
        assert i < 2*len(rows) and t in range(4) and seconds > 0
        assert keys(s, k)[2:] == (f"Prior_{s}_{k}", f"Once_{s}_{k}")
    args[0][PAIRS, 2] = args[0][PAIRS+HALF, 2] = 4
    with pytest.raises(ValueError, match="nested"):
        layouts(*args)


def test_timeline_only_uses_saved_frames():
    for s in (0, 25):
        for k in PASSES:
            assert keys(s, k)[1] == f"input_{s}"
    assert keys(12, 1)[-1] == "Once_12_1"
    with pytest.raises(ValueError, match="Unmeasured"):
        keys(12, 1000)


def test_one_misread_frame_costs_one_clip():
    data = np.full((2*HALF, 4, 64, 64), 37, np.uint8)
    # A new obstacle at cell 7, on frame three of one lit board with no obstacles.
    data[HALF, 2, 25:32, 17:24] = 122
    stats = assess(data, np.zeros((2*HALF, 4, 36)), [0, HALF])
    assert stats["exact"] == [143]+[144]*10
    assert stats["wrong"] == [[0]*4, [0, 0, 1, 0]]
    assert stats["first"][1] == [-1, -1, 7, -1]


def test_self_contained_gallery(tmp_path):
    dashboard(tmp_path, [], {"target": np.zeros((2, 4, 64, 64), np.uint8)}, {})
    page = (tmp_path/"comparison.html").read_text()
    assert not any(tag in page for tag in ("__VIEW__", "__STYLE__", "__PAYLOAD__"))
    assert "function region(" in page and '"target":"iVBOR' in page
    assert 'id="pass"' in page and 'id="count"' in page
