"""Visit order and sample boundaries for the alternating life."""
import numpy as np

from tilelife import M, TICKS, VISITS, weave


def test_order():
    streams = {"Discs": np.arange(12), "Breakout": np.arange(12)+100}
    values = weave(streams)
    assert VISITS == ("Discs", "Breakout")*12
    assert values.tolist() == [100*(j%2)+j//2 for j in range(24)]


def test_legal_windows_never_cross_a_visit():
    assert len(TICKS) == 25 and TICKS[-1] == 48000
    for i, tick in enumerate(TICKS[:-1]):
        assert M.updates(tick) == i*1969
        assert M.updates(tick+31) == i*1969
        assert M.updates(tick+32) == i*1969+1
        assert M.updates(tick+2000) == (i+1)*1969
