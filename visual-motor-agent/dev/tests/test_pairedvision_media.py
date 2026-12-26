"""Check pair placement, group offsets and exact frame labels independently."""
import base64
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

import mazecursor as maze
import paired
import pairedvision_media as media


def sample():
    p = dict(starts=np.array([[0, 35, 1 << 1]]), lights=maze.strip.lights(5, 46531)[:, 0][None])
    raw = paired.branches(p)[0][:, :, :8]
    shift = raw.copy()
    shift[0, 1, 0, 17:24, 9:16] = 37
    shift[0, 2, 1, 4:12, 8:56] = 48
    return [raw, raw.copy(), shift]


def test_move_block_and_missed_click():
    d, scores = media.collect(sample())
    assert [media.status(d, 0, a, 0) for a in range(5)] == ["Blocked", "Moved", "Blocked", "Blocked", "Missed click"]
    assert scores["aligned"] == dict(command=40, board=40, clip=5, first=5, all_five=1)
    assert scores["shifted"] == dict(command=39, board=39, clip=3, first=3, all_five=0)
    assert d["masks"][0, 2, 1, 0] == 1
    assert d["errors"][0, 2, 1, 0] == 1


def test_branch_and_history_placement():
    frames = sample()
    d, scores = media.collect(frames)
    history = [np.tile(f[:, 1], (1, 3, 1, 1)) for f in (frames[0], frames[2])]
    html = media.dashboard(frames, d, scores, history)
    data = json.loads(html.split('id="payload" type="application/json">')[1].split('</script>')[0])
    img = np.asarray(Image.open(BytesIO(base64.b64decode(data["banks"][0]))))
    items = img.reshape(-1, 64, 8, 64).transpose(0, 2, 1, 3).reshape(-1, 64, 64)
    np.testing.assert_array_equal(items[:120].reshape(3, 1, 5, 8, 64, 64), np.stack(frames))
    np.testing.assert_array_equal(items[120:].reshape(2, 1, 24, 64, 64), np.stack(history))
    assert sum(data["history_errors"][0]) == 3


def test_bad_repeat_is_rejected():
    frames = sample()
    frames[0][0, 1, 2] = frames[0][0, 0, 2]
    with pytest.raises(ValueError, match="repeated commands"):
        media.collect(frames)
