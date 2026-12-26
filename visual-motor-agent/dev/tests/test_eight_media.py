"""Task 00460. The inspector must show observations and forecasts without mixing times."""
import base64
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

import eight
from eight_media import chapter, dashboard, examples, movie, observed, positions, status, totals


def sample(n=64):
    game = eight.Game("play")
    game.current = (0, 2, 1)
    data = eight.stream("play", n)
    cmds = [3, 1, 3, 3, 0, 4] + [4]*(n-6)
    frames = np.stack([eight.advance(game, data, i, cmd) for i, cmd in enumerate(cmds)])
    planned = np.stack([np.roll(frames, -j, axis=0) for j in range(8)], axis=1)
    return data, frames, planned


def test_rebuild_after_command_frame_and_repeated_initial_state():
    data, frames, future = sample()
    recorded, events = observed(data, future)
    np.testing.assert_array_equal(recorded[24:], frames)
    assert (recorded[:24] == recorded[0]).all()
    assert (totals(recorded[:24]) == 48*64).all()
    assert events[0] == "Blocked" and events[5] == "Hit"
    assert data["timeout"][17]
    future[0, 0] = future[0, 1]
    with pytest.raises(ValueError, match="First forecast"):
        observed(data, future)


def test_different_later_forecasts_remain_independent_of_real_actions():
    data, frames, future = sample()
    future[0, 1, :15] = 0  # A tie reads as Up in this experiment.
    future[0, 2, 17:24, 9:16] = 122
    recorded, events = observed(data, future)
    rows = [chapter(*r, data, events, recorded, future) for r in examples(events, data["timeout"])]
    assert [row["name"] for row in rows][-3:] == ["First hit", "First collision", "First timeout"]
    c = rows[0]
    assert [status(c, 0, j)[0] for j in range(6)] == [
        "Match", "Replanned", "1 cell", "Match", "Match", "New scene"]
    assert status(c, 1, 4)[0] == "New scene"
    assert status(c, 6, 0)[0] == "Match"
    np.testing.assert_array_equal(rows[2]["recorded"][-1], frames[-1])
    timeline = [row["start"]+t for row, t, count in movie(rows)]
    assert timeline == sorted(set(timeline))
    assert {0, 5, 17, len(frames)-8} <= set(timeline)
    for row, t, count in movie(rows):
        assert count > 0
        np.testing.assert_array_equal(row["planned"][t], future[row["start"]+t])


def test_embedded_frames_keep_temporal_order_and_exact_pixels():
    data, frames, future = sample()
    recorded, events = observed(data, future)
    c = chapter("Midpoint", 24, 24, data, events, recorded, future)
    html = dashboard([c])
    d = json.loads(html.split('id="payload" type="application/json">')[1].split('</script>')[0])
    row = d["chapters"][0]
    actual, pred = [np.asarray(Image.open(BytesIO(base64.b64decode(row[k])))) for k in ("actual", "forecast")]
    np.testing.assert_array_equal(actual.reshape(-1, 64, 64), frames[:55])
    np.testing.assert_array_equal(pred.reshape(24, 64, 8, 64).transpose(0, 2, 1, 3), future[24:48])
    assert "__PAYLOAD__" not in html


def test_predicted_locations_retain_missing_duplicate_and_tie_cases():
    cells = np.zeros((4, 36), np.uint8)
    cells[0, 4] = 3
    cells[1, [5, 7]] = 1
    cells[2, 20] = 4
    cells[3, 1] = 5
    assert positions(cells).tolist() == [[4, 4, -1], [-2, -1, -1], [-1, -1, 20], [-3, -3, -3]]
