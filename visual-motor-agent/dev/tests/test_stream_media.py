"""Task 00285. Check the lamps, recruitment timing, sample order and held-out chart."""
import numpy as np
from PIL import Image, ImageColor
import pytest

import stream_data as D
import stream_media as M


@pytest.fixture
def trace(tmp_path):
    actual = np.empty(63000, np.uint8)
    route = np.full(63000, -1, np.int8)
    event = route.copy()
    samples = set(range(0, 63000, 125))
    seen = set()
    for visit in D.schedule():
        kind, a, b = (visit[k] for k in ("kind", "start", "stop"))
        actual[a:b] = D.KINDS.index(kind)
        samples.update((a, a+1, a+2, a+3, b-1))
        if kind in ("N", "S"):
            slot = 0 if kind == "N" else 3
            route[a+(4 if kind not in seen else 0):b] = slot
            if kind not in seen:
                event[a+3] = slot
                samples.update(range(a+1, a+6))
        seen.add(kind)
    index = np.array(sorted(samples), np.int64)
    panels = np.broadcast_to((index[None]+np.arange(5)[:, None]).astype(np.uint8)[..., None, None],
                             (5, len(index), 64, 64))
    np.savez(tmp_path/"timeline.npz", actual=actual, route=route, event=event)
    np.savez(tmp_path/"previews.npz", index=index, opening=panels[0], last=panels[1],
             target=panels[2], prediction=panels[3:])
    return M.load(tmp_path)


def trial():
    rows = {}
    for j, arm in enumerate(("Learned", "Retrieved")):
        for i, t in enumerate(M.TIMES):
            v = 10*i+j if t else 0
            rows[f"{arm}_{t}"] = dict(R=100, N=v+3, S=v+2, all=v, A=90, D=89, joint=80, order=99, Discs=50,
                                       gaps={str(g): dict(R=100, N=100, S=100, all=v+g) for g in M.GAPS})
    return dict(reversed(rows.items()))


def test_sequence_and_lamps(trace):
    playback = M.sequence(trace)
    holds = {trace.index[j]: count for j, count in playback}
    assert list(holds) == sorted(set(holds))
    assert 25 <= sum(holds.values())/M.FPS <= 60
    assert all(a in holds and a+1 in holds and b-1 in holds for a, b in zip(trace.bounds()[:-1], trace.bounds()[1:]))
    assert set(M.changes(trace.route)).issubset(holds)
    assert len(M.changes(trace.route)) == 34
    for trigger, slot in ((635, 0), (1429, 3)):
        assert holds[trigger] >= 2*M.FPS
        assert trace.event[trigger] == slot
        for i in range(trigger-3, trigger+2):
            j = np.searchsorted(trace.index, i)
            assert i in holds
            im = np.asarray(M.frame(trace, j))
            active = -1 if i <= trigger else slot
            for k, path in enumerate((-1, 0, 3)):
                color = M.COLORS[path] if path == active else M.BG
                assert tuple(im[195, 80+516*k]) == ImageColor.getrgb(color)
            for k, x in enumerate((185, 492, 799, 1106, 1413)):
                assert np.all(im[395:651, x-128:x+128] == (i+k) % 256)


def test_corrupt_trace(trace, tmp_path):
    route = trace.route.copy()
    route[635] = 0
    np.savez(tmp_path/"timeline.npz", actual=trace.actual, route=route, event=trace.event)
    with pytest.raises(ValueError):
        M.load(tmp_path)
    with pytest.raises(ValueError):
        M.sequence(trace._replace(index=trace.index[trace.index != 636]))


def test_held_out_chart(trace, tmp_path):
    raw = trial()
    data = M.scores(raw)
    assert data.recall[2].tolist() == [[100, 23, 22, 20], [100, 24, 23, 21]]
    assert data.gaps[1].tolist() == [84, 85, 87, 89, 93, 97]
    assert data.earlier.tolist() == [[100, 90, 89, 80, 99, 50]]*3
    path = tmp_path/"accuracy.png"
    M.accuracy(trace, data, path)
    assert Image.open(path).width == 960 and path.stat().st_size < 200000
    raw["Retrieved_12000"]["all"] = 96
    with pytest.raises(ValueError):
        M.scores(raw)
