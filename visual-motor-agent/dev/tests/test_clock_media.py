"""Task 00232. Clock timing, unchanged observations and all three actual dispatches."""
import numpy as np
from PIL import ImageColor
import pytest

import clock_media as M


def routes():
    ids = np.full((500, 2), -1, np.int8)
    ids[23:] = M.pairs(32, 1, 1001, 0)[np.arange(23, 500)//16]
    gains = np.zeros_like(ids, np.float32)
    gains[23:] = .5
    rows = [(ids, gains)]
    for pair in ([10, 14], [19, 0]):
        gate, weights = ids.copy(), gains.copy()
        gate[23] = pair
        gate[24:] = pair[::-1]
        weights[23:] = [.75, .25]
        rows.append((gate, weights))
    return rows


def test_sources_and_identical_schedule(tmp_path):
    clock, twenty, frozen = [tmp_path / x for x in ("clock", "twenty", "frozen")]
    with pytest.raises(ValueError, match="--long-bank"):
        M.sources(clock, twenty, frozen, None, 480000)
    assert M.sources(clock, twenty, frozen, tmp_path, 480000) == dict(
        Clock=clock, Random=tmp_path, Twenty=tmp_path)
    roots = M.sources(clock, twenty, frozen, None, 60000)
    assert roots == dict(Clock=clock, Random=frozen, Twenty=twenty)
    frames = np.zeros((500, 64, 64), np.uint8)
    for name, (ids, gains) in zip(M.ARMS, routes()):
        roots[name].mkdir()
        for key in ("switch", "shades"):
            np.savez(roots[name] / f"{key}.npz", frames=frames, ids=ids, gains=gains)
    streams = M.histories(roots, 60000)
    assert [ids[23].tolist() for ids, _ in streams["switch"][1][1:]] == [[10, 14], [19, 0]]
    ids, gains = routes()[0]
    ids[23:32] = (1, 2)
    for key in ("switch", "shades"):
        np.savez(clock / f"{key}.npz", frames=frames, ids=ids, gains=gains)
        with pytest.raises(AssertionError):
            M.histories(roots, 60000)


def test_interval_boundaries_allow_repeats_and_ignore_rank_changes():
    rows = routes()
    ids, gains = rows[0]
    ids[23:48] = [0, 3]
    ids[48:64] = [0, 4]
    clock, frozen, learned = M.inspect(rows)
    assert clock[0][47] == 25 and clock[0][48] == 1
    assert frozen[0][-1] == learned[0][-1] == 477
    gains[24] = [.6, .4]
    with pytest.raises(ValueError, match="equal votes"):
        M.inspect(rows)
    gains[24] = .5
    ids[47] = [0, 4]
    with pytest.raises(ValueError, match="16-tick"):
        M.inspect(rows)


def test_observation_clock_lights_and_timelines():
    frames = np.broadcast_to(np.arange(500).astype(np.uint8)[:, None, None], (500, 64, 64))
    traces = routes()
    rows = np.arange(20)
    for t, frame in enumerate(M.dashboard("switch", frames, traces, 60000)):
        assert frame[200, 180, 2] == t
        np.testing.assert_array_equal(frame[491, 30+16*np.arange(16), 0] > 100, np.arange(16) <= t%16)
        for x, (ids, gains) in zip(M.COLUMNS, traces):
            lights = frame[177+62*(rows//5), x+9+62*(rows%5)]
            expected = np.tile(ImageColor.getrgb(M.CARD), (20, 1))
            if t >= 23:
                for j, color in zip(ids[t], M.COLORS):
                    expected[j] = ImageColor.getrgb(color)
                    np.testing.assert_array_equal(frame[650+13*int(j), x+t], expected[j])
                cut = x+330+round(float(gains[t, 0])*156)
                np.testing.assert_array_equal(frame[360, cut-1], expected[ids[t, 0]])
                np.testing.assert_array_equal(frame[360, cut], expected[ids[t, 1]])
            np.testing.assert_array_equal(lights, expected)
        if t == 32:
            break
