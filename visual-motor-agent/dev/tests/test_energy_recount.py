"""Task 00217. Check the continuation subset, selection rule and inclusive skill cutoffs."""
from fractions import Fraction

import numpy as np
import pytest

import energy_recount as R


def test_continuations_and_raw_choices():
    assert len(R.runs(["E"])) == 14
    runs = R.runs(["F", "C"])
    assert len(runs) == 16 and runs["WarmF_s2"] == ("Warm", "F", 2)
    assert "WarmB_s1" not in runs and runs["ColdB_s1"] == ("Cold", "B", 1)
    for invalid in ([], ["B", "B"], ["C", "F", "D"], ["Known"]):
        with pytest.raises(ValueError):
            R.runs(invalid)
    error = np.array([[1, 1], [3, 2], [2, 3]], dtype=np.int64)
    raw = np.array([0, 1, 0], dtype=np.int8)
    world = np.ones_like(raw)
    for rule in "ABCDEF":
        R.L.assignments(raw, error, rule, world, "tie to A")
        with pytest.raises(AssertionError, match="Wrong assignment"):
            R.L.assignments(world, error, rule, world, "label leakage")


def test_decisions_match_each_seed_control_and_prior():
    # Exactly on the first seed's 20% floor and three points behind Known.
    # Seed 2 falls short despite beating Known. Warm loses four vs 240k.
    rows = [
        dict(start="Cold", rule="A", seed=1, auto=.20, known=.23, delta=-.03, previous=None,
             vs_previous=None, floor=.20, passed=True),
        dict(start="Cold", rule="A", seed=2, auto=.19, known=.15, delta=.04, previous=None,
             vs_previous=None, floor=.20, passed=False),
        dict(start="Cold", rule="E", seed=1, auto=.21, known=.23, delta=-.02, previous=None,
             vs_previous=None, floor=.20, passed=True),
        dict(start="Warm", rule="E", seed=1, auto=.66, known=.64, delta=.02, previous=.70,
             vs_previous=-.04, floor=None, passed=False),
    ]
    rates, controls = {}, {}
    for row in rows:
        row.update(last="discs", domain="court")
        start, rule, seed = row["start"], row["rule"], row["seed"]
        rates[start, rule, seed, "discs", "court"] = Fraction(str(row["auto"]))
        controls[start, "Known", seed, "discs", "court"] = Fraction(str(row["known"]))
        controls[start, "Auto", seed, "discs", "court"] = Fraction()
    report = dict(decisions=rows, skill=dict(ColdA=False, ColdE=True, WarmE=False))
    old = {(1, "court"): Fraction(7, 10)}
    assert R.decisions(report, rates, controls, old) == report["skill"]
    rows[-1]["passed"] = True
    with pytest.raises(ValueError, match="wrong skill decision"):
        R.decisions(report, rates, controls, old)
    rows.pop()
    with pytest.raises(ValueError, match="Missing or extra"):
        R.decisions(report, rates, controls, old)
