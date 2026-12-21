"""Small CPU fixtures. Distinct grayscale values identify each model, time and age."""
from base64 import b64decode
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

import recovery_media as M


def fixture():
    def clips(values):
        return np.broadcast_to(values[..., None, None], (*values.shape, 64, 64))

    indices = np.indices((25, 3, 5, 8, 8), dtype=np.uint8)
    values = 7*indices[0]+19*indices[1]+23*indices[2]+11*indices[3]+indices[4]
    return M.Examples(clips(np.arange(192, dtype=np.uint8).reshape(8, 24)),
                      clips(np.arange(64, dtype=np.uint8).reshape(8, 8)), clips(values),
                      np.zeros(values.shape, int), np.full((25, 3, 5, 2), 50.0))


def test_recovery_first_crossing_and_final_status():
    scores = np.array([[60, 55, 58, 58, 57], [60, 54, 57, 58, 58], [60, 54, 57, 57, 59],
                       [60, 54, 56, 57, 57], [60, 56, 57, 57, 56]], float)
    assert M.recovery_counts(scores) == [4, 1, 1, 1, 1, 2]
    assert M.recovery_counts(scores[-1:]) == [0]*6


def test_measurement_order_and_plot(tmp_path):
    summary = {"arms": {}}
    for i, arm in enumerate(M.ARMS):
        visits = {str(j): {k: {"pct": {"A": 80+i+t, "Discs": 50+j-t}} for t, k in enumerate(M.STEPS)}
                  for j in range(1, 26)}
        summary["arms"][arm] = {"visits": visits}
    scores = M.percentages(summary)
    assert scores.shape == (25, 3, 5, 2)
    assert scores[24, 2, 4].tolist() == [86, 71]
    path = tmp_path/"accuracy.png"
    M.accuracy(scores, path)
    assert Image.open(path).width == 960 and path.stat().st_size < 200000
    summary["arms"]["Quarter"]["visits"]["1"]["pre"]["pct"]["A"] = -1
    with pytest.raises(ValueError):
        M.percentages(summary)


def test_archive_shape_and_pixel_alignment(tmp_path):
    data = fixture()
    sample = data.forecasts[-1, 2, 1]
    path = tmp_path/"movies.npz"
    np.savez(path, A_video=sample[:7], Discs_video=sample[7])
    np.testing.assert_array_equal(M.forecasts(path), sample)
    np.savez(path, A_video=sample[:6], Discs_video=sample[7])
    with pytest.raises(ValueError):
        M.forecasts(path)
    M.still(data, tmp_path/"figure.png")
    still = np.asarray(Image.open(tmp_path/"figure.png"))
    assert still.shape[1] == 960 and (tmp_path/"figure.png").stat().st_size < 200000
    for index, (p, t) in enumerate(((7, 7), (3, 6))):
        history = np.asarray(M.frame(data, p, -23))
        np.testing.assert_array_equal(history[284:988:11, 30:734:11, 1], data.history[p, 0])
        movie = np.asarray(M.frame(data, p, t+1))
        for a, k in np.ndindex(3, 5):
            x, y = 256+k*140, 204+index*665+a*186
            u, v = 448+k*268, 286+a*337
            expected = data.forecasts[24, a, k, p, t]
            np.testing.assert_array_equal(still[y:y+128:2, x:x+128:2], expected)
            np.testing.assert_array_equal(movie[v:v+256:4, u:u+256:4, 1], expected)
    assert sum(n for _, _, n in M.sequence()) == 432


def test_gallery_sheets(tmp_path):
    data = fixture()
    M.gallery(data, tmp_path/"comparison.html")
    html = (tmp_path/"comparison.html").read_text()
    d = json.loads(html.split('id="data">')[1].split('</script>')[0])

    def cells(uri):
        return np.asarray(Image.open(BytesIO(b64decode(uri)))).reshape(64, 8, 64).transpose(1, 0, 2)

    for v, a, k in ((0, 2, 0), (18, 1, 4), (24, 0, 2)):
        points = cells(d["visits"][v][a][k])
        for p in range(8):
            np.testing.assert_array_equal(points[p], data.forecasts[v, a, k, p, 7 if p == 7 else 6])
        np.testing.assert_array_equal(cells(d["final"][a][k][3]), data.forecasts[-1, a, k, 3])
