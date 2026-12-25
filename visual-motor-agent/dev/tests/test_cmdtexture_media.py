"""CPU checks for paired commands, error zoom, and the movie and gallery layouts."""
import numpy as np

from cmdtexture_media import (HALF, PASSES, SIGMAS, dashboard, details, examples,
                              moments, report)


def sample():
    starts = np.full((11, 72, 12), -1, np.int16)
    starts[:, :, :2] = (12, 35)
    starts[:, 60:, :2] = 34
    for k in range(11):
        starts[k, :, 2:k+2] = np.arange(k)
    commands = np.resize(np.array(list("UDLRC"), "S1"), 72)
    codes = np.random.default_rng(45405).permutation(commands)
    return examples(starts.reshape(-1, 12), np.repeat(np.arange(11), 72), np.tile(codes, 11))


def test_gallery_positions_and_repeated_reference():
    rows = sample()
    assert len(rows) == 66 and rows[0]["index"] == 36 and rows[0]["action"] == "U"
    assert [r["index"] for r in rows[:6]] == [36, 22, 28, 37, 31, 66]
    for s in SIGMAS:
        assert tuple(k for i, sigma, k, _, _ in moments(rows) if sigma == s and i == 0) == PASSES


def test_same_square_and_cursor_even_if_light_off():
    frame = np.zeros((64, 64), np.uint8)
    frame[4:12, 38:46] = 48
    frame[32:40, 8:16] = 168
    row = sample()[3]
    assert row["action"] == "R"
    command, cursor = details(frame, row)
    assert command.shape == cursor.shape == (8, 8)
    assert np.all(command == 48) and np.all(cursor == 168)


def test_single_misread_frame_costs_one_layout():
    data = np.full((HALF, 4, 64, 64), 37, np.uint8)
    data[36, 2, 25:32, 9:16] = 122
    result = report(data, np.zeros((HALF, 4, 36), np.uint8), [36])
    assert result["exact"] == [71]+[72]*10
    assert result["first"] == [[-1, -1, 6, -1]]


def test_gallery_contains_pixels_and_no_missing_templates(tmp_path):
    dashboard(tmp_path, [], {"Off_0_0": np.zeros((2, 4, 64, 64), np.uint8)}, {})
    html = (tmp_path/"comparison.html").read_text()
    assert 'id="pass"' in html and 'id="count"' in html
    assert '"Off_0_0":"iVBOR' in html and 'function load(' in html
    assert not any(tag in html for tag in ("__STYLE__", "__READER__", "__PAYLOAD__"))
