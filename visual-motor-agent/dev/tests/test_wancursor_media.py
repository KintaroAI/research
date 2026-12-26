"""Task 00470. Keep raw matched pixels and distinguish a diagnostic guess from a clear cursor."""
import base64
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

import mazecursor as maze
import wancursor_media as media
from wancursor_scores import score


def fixture():
    lamps = maze.strip.lights(32, 47077)[:, 0]
    actions = np.arange(32, dtype=np.int8) % 5
    small = np.stack([maze.frame((35, 4 if t % 2 else 35, 1 << 7), a, lamps[t]) for t, a in enumerate(actions)])
    y, x = np.mgrid[:64, :64]
    dy, dx = abs(y-60), abs(x-52)
    large = small.copy()
    large[:, (np.minimum(dx, dy) <= 1) & (np.maximum(dx, dy) <= 4)] = 168
    large[small == 246] = 246
    inputs = dict(original=small[None], enlarged=large[None], actions=actions[None],
                  small=small[None].copy(), large=large[None].copy())
    inputs["small"][0, 25, 57:, 49:56] = 37
    inputs["small"][0, 25, 60, 52] = 95
    return inputs


def test_only_strict_cursor_counts_and_tail_occurrences():
    inputs = fixture()
    scores, _ = score(inputs)
    stats = media.analyze(inputs, scores)
    assert stats["small"]["cursor"][0, 25] == -1
    assert stats["small"]["peak"][0, 25] == 35
    assert media.examples(stats)["Cursor gained"] == (0, 25)
    groups = media.summarize(scores)
    assert groups["tail"][0]["small"] == 7 and groups["tail"][0]["gained"] == 1
    assert groups["tail"][-1]["small"] == 0 and groups["tail"][-1]["large"] == 1
    assert groups["overlap"][0]["count"] == groups["separate"][0]["count"] == 4
    scores["small_cursor"][0, 25] = True
    with pytest.raises(AssertionError):
        media.analyze(inputs, scores)


def test_image_order_and_bottom_row_crop():
    inputs = fixture()
    scores, _ = score(inputs)
    stats = media.analyze(inputs, scores)
    page = media.dashboard(inputs, stats, media.summarize(scores))
    row = json.loads(page.split('id="payload" type="application/json">')[1].split('</script>')[0])["rows"][0]
    image = np.asarray(Image.open(BytesIO(base64.b64decode(row["image"]))))
    frames = image.reshape(4, 32, 64, 64)
    for j, k in enumerate(media.KEYS):
        np.testing.assert_array_equal(frames[j], inputs[k][0])
    np.testing.assert_array_equal(media.crop(frames[3, 25], 35), frames[3, 25, 48:, 44:60])
    assert [t for _, t, _ in media.story(stats)] == list(range(24, 32))


def test_location_and_command_ties():
    cells = np.zeros((5, 36), np.uint8)
    cells[1:4, 0] = 1
    cells[1, 1], cells[2, 1], cells[4, -1] = 5, 1, 3
    assert media.cursor(cells).tolist() == [-1, -3, -2, 0, 35]
    frames = np.zeros((2, 64, 64), np.uint8)
    frames[0] = 255
    assert media.calls(frames).tolist() == [-1, -2]
