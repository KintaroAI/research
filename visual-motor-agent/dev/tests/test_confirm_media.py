"""CPU checks of feedback timing, live error attribution and held-out controls."""
import numpy as np
from PIL import Image, ImageColor
import pytest

import confirm_data as D
import confirm_media as M


def trial():
    rows = {}
    for j, arm in enumerate(M.ALL):
        for i, t in enumerate(M.TIMES):
            v = i*7+j
            counts = {k: dict(hits=23000+v, n=24576) for k in ("R", "N")}
            rows[f"{arm}_{t}"] = dict(R=100, N=99, S=98, all=v, interior=dict(all=v+2),
                                       glyphs=dict(counts=counts),
                                       gaps={str(g): dict(all=v+g) for g in (12, 16)})
    return dict(reversed(rows.items()))


@pytest.fixture
def trace(tmp_path):
    actual = np.empty(63000, np.uint8)
    samples = set()
    for visit in D.stream_data.schedule():
        a, b = visit["start"], visit["stop"]
        actual[a:b] = M.KINDS.index(visit["kind"])
        samples.update(range(a, a+4))
    noise = D.noise()
    for i in np.flatnonzero(noise):
        samples.update(range(i, i+4))
    idx = np.array(sorted(samples), np.int64)
    route = np.where(actual == M.N, 0, -1).astype(np.int8)[None].repeat(2, axis=0)
    after = route.copy()
    after[0, noise] = -1-route[0, noise]
    route[0, np.flatnonzero(noise)+1] = after[0, noise]
    streak = np.zeros_like(route)
    streak[1, noise] = 1
    hits = np.full_like(route, 16, dtype=np.uint8)
    hits[route != np.where(actual == M.N, 0, -1)] = 0
    shown = hits.copy()
    shown[:, noise] = 0
    np.savez(tmp_path/"timeline.npz", actual=actual, route=route, after=after, streak=streak, hits=hits,
             displayed_hits=shown, loss=np.ones_like(route, dtype=np.float32), probe=shown < 16, noise=noise)
    panels = np.broadcast_to(idx[None, :, None, None].astype(np.uint8), (2, len(idx), 64, 64)).copy()
    displayed = panels.copy()
    displayed[:, noise[idx]] += 1
    pred = panels+23
    pred[1] += 52
    np.savez(tmp_path/"previews.npz", index=idx, last=panels+5, target=panels, displayed=displayed, prediction=pred)
    return M.load(tmp_path)


def test_live_and_chart(trace, tmp_path):
    raw = trial()
    data = M.scores(raw)
    assert data.progress[0].tolist() == [[0, 3152], [1, 3150], [2, 3148], [3, 3146]]
    assert data.final[3].tolist() == [100, 99, 98, 59, 61, 71, 75]
    rows = M.live(trace)
    assert rows[0].tolist() == [325, 0, 325, 0, 5200, 0, 0, 0, 5200]
    assert rows[1].tolist() == [325, 325, 0, 5200, 5200, 0, 0, 0, 0]
    assert rows[2, 0] == rows[3, 0] == 11
    np.testing.assert_array_equal(rows[:-1].sum(0), rows[-1])
    path = tmp_path/"accuracy.png"
    M.accuracy(trace, data, path)
    assert Image.open(path).width == 960 and path.stat().st_size < 200000
    raw["TwoNoisy_24000"]["glyphs"]["counts"]["N"]["hits"] = 50000
    with pytest.raises(ValueError):
        M.scores(raw)


def test_windows_and_feedback(trace):
    starts = M.cases(trace)
    assert {(trace.actual[i], bool(trace.noise[i])) for i in starts} == {
        (k, f) for k in (M.R, M.N) for f in (False, True)}
    assert min(starts) >= M.CUTOFF
    seq = list(M.sequence(trace))
    assert 35 <= sum(n for _, _, _, n in seq)/M.FPS < 60
    for case, i in enumerate(starts):
        selected = [(trace.index[j], seen) for a, j, seen, _ in seq if case == a]
        assert selected == [(i+d, v) for d in range(4) for v in (False, True)]
        j = np.searchsorted(trace.index, i)
        for seen in (False, True):
            im = np.asarray(M.frame(trace, case, j, seen))
            for arm, y in enumerate((235, 482)):
                for col, slot in enumerate((-1, 0, 3)):
                    color = M.COLORS[slot] if slot == trace.route[arm, i] else M.BG
                    assert tuple(im[y+110, 85+103*col]) == ImageColor.getrgb(color)
                for x, field in zip((376, 596, 816, 1036), ("last", "prediction", "displayed", "target"), strict=True):
                    tile = im[y+20:y+212:3, x:x+192:3, 1]
                    assert np.array_equal(tile, getattr(trace, field)[arm, j]) == (seen or x < 816)


def test_bad_feedback(trace, tmp_path):
    raw = dict(np.load(tmp_path/"previews.npz"))
    raw["displayed"] = raw["target"]
    np.savez(tmp_path/"previews.npz", **raw)
    with pytest.raises(ValueError):
        M.load(tmp_path)
