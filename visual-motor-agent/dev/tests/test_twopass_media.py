"""CPU tests for the raw-vs-raw comparison of feedback and training changes."""
import numpy as np

from twopass_media import (ARMS, SIGMAS, SAVES, commands, dashboard, detail_tiles, keys)


def test_only_the_inputs_and_once_first_pass_can_share_pixels():
    for arm in ARMS:
        for sigma in SIGMAS:
            assert len(set(keys(arm, sigma, 0))) == 1
            first, averaged, twice = keys(arm, sigma, 1)
            assert first == averaged and twice != first
            for k in SAVES[1:]:
                assert len(set(keys(arm, sigma, k))) == 3


def test_four_frame_readout_including_dark_tie_and_threshold():
    clips = np.full((5, 4, 64, 64), 48, np.uint8)
    clips[1, :, 4:12, 48:56] = 180
    clips[2, :, 4:12, 8:16] = 170
    clips[2, :, 4:12, 18:26] = 170
    clips[3, 0, 4:12, 8:16] = 255
    clips[3, 1:, 4:12, 28:36] = 160
    clips[4, :, 4:12, 38:46] = 114
    assert commands(clips) == ["Off", "Click", "Tie", "Left", "Off"]
    clips[4, 0, 4:12, 38:46] += 2
    assert commands(clips)[4] == "Right"


def test_detail_follows_previous_layout_14_failure():
    row = dict(base=13, action="D", start=[30, 7])
    frame = np.zeros((64, 64), np.uint8)
    frame[4:12, 18:26], frame[24:32, 16:24], frame[56:64, 8:16] = 181, 233, 167
    command, area, title = detail_tiles(frame, row)
    assert command.shape == area.shape == (8, 8) and title == "Target"
    assert np.all(command == 181) and np.all(area == 233)
    _, area, title = detail_tiles(frame, dict(row, base=5))
    assert title == "Cursor" and np.all(area == 167)


def test_viewer_controls_and_texture_readout(tmp_path):
    dashboard(tmp_path, [], {}, {})
    page = (tmp_path/"comparison.html").read_text()
    assert "__" not in page and 'id="light"' in page and 'id="pass"' in page
    for fn in ("load", "paint", "readout", "chooseLayout", "render"):
        assert page.count("function "+fn+"(") == 1
    assert "Four-frame command" in page
    assert '"arms":["Once","Once + averaging","Twice"]' in page
