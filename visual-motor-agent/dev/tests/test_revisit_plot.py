import pytest

import revisit_plot as P
from revisit_train import schedule


def row(key):
    ticks = schedule(key)[1]
    return dict(saves=ticks,checkpoints={str(t):dict(pct=dict(A=t,Discs=t)) for t in ticks})


def test_visits():
    pre=P.before_visits(row("SmallReplay"),1)
    assert pre[0]["A"]==0
    assert pre[240000]["A"]==245000
    pre.update(P.before_visits(row("Visits"),7))
    assert pre[280000]["A"]==40000
    assert pre[1000000]["A"]==778000
    assert list(pre)==list(range(0,1000001,40000))
    bad=row("Visits")
    bad["saves"][-1] -= 1000
    with pytest.raises(ValueError):
        P.before_visits(bad,7)
