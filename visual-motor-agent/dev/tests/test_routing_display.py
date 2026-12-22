"""Synthetic, independent cell IDs make swaps and time indexing visible."""
from base64 import b64decode
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

import routing_display as M


def fixture():
    cells = np.arange(16, dtype=np.uint8)
    routes = np.stack([np.roll(cells, 1), np.roll(cells, 5)])
    common = []
    outputs = []
    for ids in routes:
        pages = [cells]
        for _ in range(4):
            pages.insert(0, pages[0][np.argsort(ids)])

        def image(a):
            return a.reshape(-1, 4, 4).repeat(16, 1).repeat(16, 2)

        common.append(image(np.repeat(pages, [2, 7, 7, 7, 1], axis=0)))
        outputs.append(image(np.repeat([cells, cells[ids]], [6, 2], axis=0)))
    forecast = np.broadcast_to(np.arange(16, dtype=np.uint8).reshape(2, 8, 1, 1)+100, (2, 8, 64, 64))
    return dict(routes=routes, history=np.stack(common), forecast=forecast, future=np.stack(outputs))


def test_history_only_diagram_and_gallery(tmp_path):
    x = fixture()
    np.savez(tmp_path/"example.npz", **x)
    data = M.load(tmp_path/"example.npz")
    M.gallery(data, tmp_path/"routing.html")
    html = (tmp_path/"routing.html").read_text()
    rows = json.loads(html.split('id="data">')[1].split("</script>")[0])
    for i, row in enumerate(rows):
        assert row["routes"] == x["routes"][i].tolist()
        for key in ("diagram", "history", "forecast", "future"):
            sheet = np.asarray(Image.open(BytesIO(b64decode(row[key]))))
            pixels = sheet.reshape(-1, 64, 8, 64).transpose(0, 2, 1, 3).reshape(-1, 64, 64)
            if key == "diagram":
                np.testing.assert_array_equal(pixels[:3], x["history"][i, [9, 16, 23]])
                np.testing.assert_array_equal(pixels[3], x["future"][i, 6])
            else:
                np.testing.assert_array_equal(pixels, x[key][i])
    data["future"].fill(207)
    assert [r["diagram"] for r in M.payload(data)] == [r["diagram"] for r in rows]


@pytest.mark.parametrize("key", ["routes", "history", "future", "forecast"])
def test_invalid_archive(tmp_path, key):
    x = fixture()
    if key == "routes":
        x[key][0, 3] = 16
    elif key == "history":
        x[key][1, -1] = 23
    elif key == "future":
        x[key][0, 7] = 28
    else:
        x[key] = x[key][:, :7]
    np.savez(tmp_path/"example.npz", **x)
    with pytest.raises(ValueError):
        M.load(tmp_path/"example.npz")


def test_movie_grid_timing():
    x = fixture()
    assert [h for h, _ in M.sequence()] == [*range(-23, 9), None]
    for h in (-23, 0, 7, 8, None):
        im = np.asarray(M.frame(x, h))
        for i in range(2):
            y = 220+284*i
            history, future, pred = (x[k][i] for k in ("history", "future", "forecast"))
            if h is None:
                refs = [history[-1], future[6], pred[6], pred[7]]
            elif h > 0:
                refs = [history[16], history[-1], future[h-1], pred[h-1]]
            else:
                refs = [None]*3+[history[h+23]]
            for j, target in enumerate(refs):
                if target is not None:
                    pos = 212+315*j
                    np.testing.assert_array_equal(im[y:y+256:4, pos:pos+256:4, 1], target)
