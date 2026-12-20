from fractions import Fraction
from itertools import product

import joint_long_eval as J


def test_omit_cycle_preserves_last_world_and_seed():
    rates = {key: Fraction(24 if key[1] == "Known" else 21, 100)
             for key in product((1, 2), ("C", "Known"), J.DOMAINS, J.DOMAINS, J.ENDS)}
    assert len(J.comparisons(rates)) == 8
    assert all(row["passed"] for row in J.comparisons(rates))
    rates[2, "C", "discs", "court", 160000] -= Fraction(1, 1000000)
    assert all(row["passed"] for row in J.comparisons(rates, 160000))
    for omitted in (None, 200000, 240000):
        failed = [row for row in J.comparisons(rates, omitted) if not row["passed"]]
        assert len(failed) == 1
        row = failed[0]
        assert (row["seed"], row["last"], row["domain"]) == (2, "discs", "court")
        assert row["delta"] < -.03


def test_floors_when_both_rules_are_weak():
    rates = {key: Fraction(1, 10)
             for key in product((1, 2), ("C", "Known"), J.DOMAINS, J.DOMAINS, J.ENDS)}
    for row in J.comparisons(rates):
        assert row["passed"] == (row["domain"] == "discs")
