"""Inclusive, paired +16 decisions for vm-00204."""
from fractions import Fraction as Q

import pytest

import recruit_eval as E


def fixture():
    return {(run, tick, d, path): E.FLOORS[d]
            for run in E.P.SPECS for tick in E.F.steps(run)
            for d in E.P.ROUTES for path in ("selected", d)}


def test_equal_recording_weights():
    rows = [dict(square=[0, x, 0], n=[10, n, 10]) for n, x in [(10, .4), (100, .2)]]
    assert E.accuracy(rows, "orbit") == Q(3, 10)
    rows[0]["n"][1] = 3
    with pytest.raises(ValueError):
        E.accuracy(rows, "orbit")


def test_advantage_and_recruitment():
    rates = fixture()
    for seed in (1, 2):
        for t in E.P.CHECKPOINTS[-2:]:
            rates[f"Hunger_s{seed}", t, "orbit", "selected"] += E.MARGIN
            rates[f"Plain_s{seed}", t, "court", "selected"] += E.MARGIN
    both = dict(Plain=True, Hunger=True)
    result = E.compare(rates, both)
    assert result["hunger_advantage"] and all(result["success"].values())
    assert not E.compare(rates, dict(Plain=True, Hunger=False))["hunger_advantage"]
    rates["Plain_s2", 340000, "court", "selected"] += Q(1, 10000)
    assert not E.compare(rates, both)["hunger_advantage"]


def test_retention_comparison_and_first_pass():
    rates = fixture()
    for t in E.P.CHECKPOINTS:
        rates["Plain_s1", t, "orbit", "orbit"] = 0
        if t < 316000:
            rates["Plain_s1", t, "orbit", "selected"] = 0
    rates["Base_s1", 240000, "court", "selected"] += E.MARGIN
    rates["Known_s1", 340000, "discs", "selected"] += 2*E.MARGIN
    both = dict(Plain=True, Hunger=True)
    trial = E.compare(rates, both)["trials"]["Plain_s1"]
    assert trial["first_square"] == {"selected": 316000, "orbit": None}
    assert trial["skill"]
    rates["Base_s1", 240000, "court", "selected"] += Q(1, 10000)
    rates["Known_s1", 340000, "discs", "selected"] += Q(1, 10000)
    result = E.compare(rates, both)
    assert not result["success"]["Plain"]
    checks = result["trials"]["Plain_s1"]["checks"]
    assert not checks["court"]["retained"] and checks["court"]["near_control"]
    assert not checks["discs"]["near_control"] and checks["discs"]["retained"]
