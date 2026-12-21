import pytest

import balance_plot as P


def arm(ticks):
    return dict(saves=ticks,checkpoints={str(t):dict(pct=dict(A=88,Discs=50)) for t in ticks})


def test_visit_grid_excludes_last_and_counts_a_only():
    result = P.series(arm([0,40000,81000,122000,163000,204000,245000,246000]), replay=True)
    assert list(result) == list(range(0,240001,40000))
    with pytest.raises(ValueError):
        P.series(arm([0,40000,80000]), replay=True)


def test_joins_check_both_tasks():
    assert list(P.join(P.series(arm([0,240000])),P.series(arm([0,760000]),origin=-240000))) == [0,240000,1000000]
    with pytest.raises(ValueError):
        P.join({240000:dict(A=87,Discs=52)}, {240000:dict(A=88,Discs=52)})
    with pytest.raises(ValueError):
        P.join({240000:dict(A=87,Discs=52)}, {241000:dict(A=87,Discs=52)})


def test_joint_percent_uses_disagreements():
    a = arm([500])
    row = a["checkpoints"]["500"]
    row["pct"]["D"] = 87
    row["pairs"] = dict(disagree=dict(total=40,both=28),all=dict(total=50,both=30))
    assert P.series(a)[500]["joint"] == 70
    assert "joint" not in row["pct"]
