"""Task 00286. Live choices and outcomes must be visible in the correct order."""
import numpy as np
from PIL import Image, ImageColor
import pytest

import hidden_media as M
import stream_data as D


def summary():
    rows = {}
    for j, arm in enumerate(M.ALL):
        for i, t in enumerate(M.TIMES):
            v = 8*i+j
            rows[f"{arm}_{t}"] = dict(R=100, S=v+4, N=v+2, all=v, interior=dict(all=v+1),
                                       gaps={str(g): dict(all=v+g) for g in (3, 4, 6, 8, 12, 16)})
    return dict(reversed(rows.items()))


@pytest.fixture
def trace(tmp_path):
    actual = np.empty(63000, np.uint8)
    route = np.full((2, 63000), -1, np.int8)
    event, probe = route.copy(), np.zeros_like(route, bool)
    samples = set()
    for visit in D.schedule():
        a, b = visit["start"], visit["stop"]
        actual[a:b] = D.KINDS.index(visit["kind"])
        samples.update(range(a, a+8))
        samples.add(b-1)
    for k, slot in ((M.N, 0), (6, 3)):
        rows = np.where(actual == k)[0]
        event[:, rows[3]] = slot
        route[:, rows[4:]] = slot
    after = route.copy()
    after[event != -1] = event[event != -1]
    # The first R following N has a conflicting prediction under Hidden.
    changed = 3644
    assert actual[changed] == M.R
    route[1, changed] = 0
    probe[1, changed] = True
    index = np.array(sorted(samples), np.int64)
    hits = np.full_like(route, 16, dtype=np.uint8)
    hits[1, changed] = 0
    np.savez(tmp_path/"timeline.npz", actual=actual, route=route, after=after, event=event, hits=hits,
             probe=probe, loss=probe.astype(np.float32), threshold=np.array([.05, .05]))
    panels = np.broadcast_to(index[None, :, None, None].astype(np.uint8), (2, len(index), 64, 64)).copy()
    opening = panels.copy()
    opening[1, actual[index] == M.N] += 1
    pred = panels+45
    pred[1] += 76
    np.savez(tmp_path/"previews.npz", index=index, opening=opening, last=panels+1, target=panels+2, prediction=pred)
    return M.load(tmp_path)


def test_live_timing_and_feedback(trace):
    plan = list(M.sequence(trace))
    assert 30 <= sum(n for _, _, n in plan)/M.FPS <= 60
    starts = trace.switches()
    assert len(starts) == 15 and list(starts[:2]) == [632, 3644]
    assert [trace.index[j] for j, reveal, _ in plan if not reveal] == starts.tolist()
    for i in (632, 635, 636, 3644, 3645):
        j = np.searchsorted(trace.index, i)
        for reveal in (False, True):
            im = np.asarray(M.frame(trace, j, reveal))
            for row, y in enumerate((235, 482)):
                for col, slot in enumerate((-1, 0, 3)):
                    color = M.COLORS[slot] if trace.route[row, i] == slot else M.BG
                    assert tuple(im[y+110, 85+103*col]) == ImageColor.getrgb(color)
                for x, field in zip((376, 596, 816, 1036), ("opening", "last", "prediction", "target"), strict=True):
                    expected = getattr(trace, field)[row, j]
                    equal = np.array_equal(im[y+20:y+212:3, x:x+192:3, 1], expected)
                    assert equal == (reveal or field != "target")


def test_plot(trace, tmp_path):
    raw = summary()
    scores = M.scores(raw)
    assert scores.checkpoints[:, 2].tolist() == [[16, 17, 18], [17, 18, 19]]
    assert scores.final[-1].tolist() == [100, 69, 71, 67, 68, 79, 83]
    path = tmp_path/"accuracy.png"
    M.accuracy(trace, scores, path)
    assert Image.open(path).width == 960 and path.stat().st_size < 200000
    raw["Hidden_63000"]["all"] = 99
    with pytest.raises(ValueError):
        M.scores(raw)


def test_wrong_preview(trace, tmp_path):
    raw = dict(np.load(tmp_path/"previews.npz"))
    raw["opening"] = raw["opening"][::-1].copy()
    raw["opening"][1, 0] += 1
    np.savez(tmp_path/"previews.npz", **raw)
    with pytest.raises(ValueError):
        M.load(tmp_path)
    with pytest.raises(ValueError):
        list(M.sequence(trace._replace(index=trace.index[trace.index != 3644])))
