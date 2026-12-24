"""Square replay checks independent of model and experiment files."""
import base64
from io import BytesIO
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import square_media as media


def test_brightness_is_aggregated_without_a_threshold():
    tiles = np.full((3, 4, 5, 8, 8), 48, np.uint8)
    tiles[0, 3, 4, 1, 2] += 1
    tiles[1, 0, 1, 3, 3] += 1
    tiles[1, 1, 0, 1, 1] += 1
    tiles[2, 0, 0] = 255
    tiles[2, 1:, 2] = 153
    result, sums, gaps = media.decode(tiles)
    assert result.tolist() == [b"C", b"?", b"L"]
    assert gaps[0] == 1 and media.gap(sums[0]) == 1/256
    assert gaps[1] == 0 and media.gap(sums[1]) == 0
    assert np.array_equal(result.astype("U1"), media.world.read(tiles))


def test_weak_leads_are_strict_and_ties_count():
    pixels = np.zeros((180, 1, 4, 5, 8, 8), np.uint8)
    pixels[:90, :, :, 0] = 1
    pixels[90, 0, 3, 3, 2, 1] = 1
    actions = np.full((180, 1), b"?", "S1")
    actions[:90] = b"U"
    actions[90] = b"R"
    diag = dict(ties=89, weak=90, margin=(90+1/256)/180)
    media.check_signals(pixels, actions, diag)
    with pytest.raises(ValueError, match="margin"):
        media.check_signals(pixels, actions, {**diag, "weak": 180})
    actions[90] = b"?"
    with pytest.raises(ValueError, match="brightness"):
        media.check_signals(pixels, actions, diag)


def test_both_clocks_and_equal_frame_pair():
    points = media.stages()
    assert len(points["life"]) == 27 and len(points["switch"]) == 9
    assert points["switch"][-1]["ticks"] == dict(Ordinary=100032, Fresh=100001)
    assert not points["switch"][-1]["aligned"]
    for name, arms in (("life", media.LIFE), ("switch", media.SWITCH)):
        for a in arms:
            ticks = tuple(c["ticks"][a] for c in points[name] if c["aligned"])
            expect = media.world.SCHEDULE["Fresh" if name == "switch" else a]
            assert ticks == tuple(expect)


def test_click_updates_state_and_png_round_trip():
    start = np.array([0, 1, 7])
    text = np.array(list("RCDC"), "S1")
    boards = np.array([[0, 1], [1, 1], [1, 7], [7, 7], [7, 7]])
    signals = media.world.lights(4, media.world.TEST_SEED)
    frames = np.zeros((4, 8, 64, 64), np.uint8)
    for i, cmd in enumerate("RCDC"):
        frames[i, :4] = media.world.signal(*boards[i], cmd, signals[i])
    tiles = media.world.extract(frames)
    actions, sums, _ = media.decode(tiles)
    assert np.array_equal(text, actions)
    args = (start, actions, boards, [2, 4], tiles, sums)
    row = media.trial(*args)
    assert row["a"] == "RCDC"
    row["full"] = frames[:, 0]
    packed = media.packed(row)
    strip = np.asarray(Image.open(BytesIO(base64.b64decode(packed["tiles"]))))
    assert np.array_equal(strip.reshape(4, 4, 8, 5, 8).transpose(0, 1, 3, 2, 4), tiles)
    first = np.asarray(Image.open(BytesIO(base64.b64decode(packed["full"]))))
    assert np.array_equal(first.reshape(4, 64, 64), frames[:, 0])
    boards[2, 1] = 1
    with pytest.raises(ValueError, match="response"):
        media.trial(*args)
