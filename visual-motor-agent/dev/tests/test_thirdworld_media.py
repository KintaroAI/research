"""Check attribution at world boundaries and between prediction contests."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import thirdworld_media as m


def test_off_cadence_clocks():
    ids = np.array([[0, 1, 2], [2, 1, 0], [1, 0, 2]], np.uint8)
    trace = dict(origin=np.array([40, 56, 72]), ids=ids,
                 after=np.array([[2, 1], [1, 0], [0, 2]], np.uint8),
                 writes=np.repeat(ids[:, :2], [17, 16, 16], axis=0))
    assert m.state_at(trace, 0) == ([0, 0, 0], [])
    assert m.state_at(trace, 48) == ([17, 17, 0], [2, 1])
    assert m.state_at(trace, 52) == ([17, 21, 4], [2, 1])
    assert m.state_at(trace, 80) == ([33, 49, 16], [0, 2])


def test_first_pure_breakout_update():
    origins = np.arange(40, m.END-7, 16)
    ids = np.tile(np.array([0, 2, 1], np.uint8), (len(origins), 1))
    trace = dict(origin=origins, ids=ids, after=ids[:, :2],
                 writes=np.repeat(ids[:1, :2], m.END-31, axis=0),
                 errors=np.zeros(ids.shape), mean=np.zeros(len(ids)))
    totals, court = m.timed_counts(trace)
    assert totals[-1].tolist() == [59969, 0, 59969]
    assert court[origins == 4008].tolist() == [[16, 0]]
    assert court[origins == 4024].tolist() == [[32, 1]]
    assert court[-1].tolist() == [20000, 19690]
    row = m.section(trace, 4000, 6000, mixed=False)
    assert row["steps"] == [1969, 0, 1969] and row["ticks"] == 1969
    assert row["offers"] == [0, row["trials"], 0]
