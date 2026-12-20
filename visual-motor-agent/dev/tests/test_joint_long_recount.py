"""Task 00218. Verify the forecast decisions and their links to both 60k archives."""
from copy import deepcopy
from fractions import Fraction
from itertools import product

import pytest

import joint_long_recount as R


def test_exact_limits_and_missing_phase():
    rates, rows = {}, []
    for seed, last, d in product(R.SEEDS, R.DOMAINS, R.DOMAINS):
        floor = Fraction(1, 5 if d == "court" else 10)
        rates["Long", "C", seed, last, d] = floor
        rates["Long", "Known", seed, last, d] = floor + Fraction(3, 100)
        rows.append(dict(start="Long", seed=seed, last=last, domain=d, auto=float(floor),
                         known=float(floor)+.03, floor=float(floor), previous=None,
                         vs_previous=None, delta=-.03, passed=True))
    report = dict(skill=True, decisions=rows)
    assert R.decisions(report, rates) is True
    # One phase violates the floor despite remaining within three points of Known.
    rates["Long", "C", 1, "court", "court"] = Fraction(19, 100)
    rates["Long", "Known", 1, "court", "court"] = Fraction(22, 100)
    rows[0].update(auto=.19, known=.22)
    with pytest.raises(ValueError, match="wrong skill decision"):
        R.decisions(report, rates)
    report["skill"] = rows[0]["passed"] = False
    assert R.decisions(report, rates) is False
    rows.pop()
    with pytest.raises(ValueError, match="Missing or extra"):
        R.decisions(report, rates)


def test_prefix_identity_and_raw_detections(monkeypatch):
    roots = {"C": ("vm202", {"scores": {}}), "Known": ("vm201", {"scores": {}})}
    report = {"prefix": {}}
    for run, (_, rule, seed) in R.RUNS.items():
        row = {d: {"a": [seed/4]} for d in R.DOMAINS}
        roots[rule][1]["scores"][f"Cold{rule}_s{seed}"] = {"60000": row}
        report["prefix"][run] = deepcopy(row)

    def checkpoint(out, frames, masks, run, spec, step):
        start, rule, seed = spec
        assert (out, start, step) == (roots[rule][0], "Cold", 60000)
        assert run == f"Cold{rule}_s{seed}"
        return None, {d: [({"a": [seed/4]}, Fraction(1, 4))] * 4 for d in R.DOMAINS}

    monkeypatch.setattr(R.L, "checkpoint", checkpoint)
    R.prefixes(report, roots, {}, {})
    report["prefix"]["LongC_s1"]["court"]["a"] = [.5]
    with pytest.raises(ValueError, match="60k summary changed"):
        R.prefixes(report, roots, {}, {})
    roots["C"][1]["scores"]["ColdC_s1"]["60000"]["court"]["a"] = [.5]
    with pytest.raises(AssertionError, match="ColdC_s1 60k court"):
        R.prefixes(report, roots, {}, {})
