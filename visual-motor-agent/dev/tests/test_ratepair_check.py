"""Task 00380. Prior confirmations, matched schedules, prefixes and paired tests."""
import numpy as np
import pytest

import ratepair_check as R


def test_retained_g_gets_quarter_on_return_and_keeps_its_clock():
    w = np.repeat([4, 0, 4, 5, 4], [7, 64, 70, 1, 2]).astype(np.uint8)
    promoted = np.zeros(len(w), bool)
    promoted[[6, 70, 134]] = True
    logs, rates, states, keep = R.intervention(w, promoted, (0, 7, 71, 135, 141, 142, 144))
    assert logs["cold"].nonzero()[0].tolist() == [7]
    assert rates[7:141].all() and rates.sum() == 134 and keep.sum() == 64
    assert states[7]["slow"][4] == 5024
    assert states[135]["slow"][4] == 5056 and states[135]["cold_rate"]
    assert states[141]["live"][4] == 5094 and not states[142]["cold_rate"]
    assert states[144]["live"][4] == 5058 and not states[144]["cold_rate"]


def test_unconfirmed_interruption_cannot_change_last_owner():
    w = np.repeat([0, 5, 4], [63, 1, 1]).astype(np.uint8)
    logs, rates, states, keep = R.intervention(w, np.zeros(len(w), bool), (0, 63, 64, 65))
    assert not rates[63:].any() and rates[:63].all() and np.array_equal(rates, keep)
    assert states[63]["resident"].tolist() == [4] and not logs["cold"][-1]
    spurious = np.zeros(len(w), bool)
    spurious[63] = True
    with pytest.raises(ValueError):
        R.intervention(w, spurious, (0, 65))


def test_loss_on_intervention_tick_still_matches_per_writer():
    w = np.array([0, 0, 5, 4, 0, 1, 4], np.uint8)
    control = np.array([1, 1, 0, 0, 0, 1, 0], bool)
    rates = np.array([1, 1, 0, 1, 1, 1, 1], bool)
    first, same = R.shared_prefix(w, rates, control)
    assert first.tolist() == [5, 8, 8, 8, 4, 8]
    assert same.tolist() == [True]*6+[False]
    rates[2] = True
    with pytest.raises(ValueError):
        R.shared_prefix(w, rates, control)


def fixtures():
    result = {}
    for arm, init, final in (("One", 88, 80), ("Keep", 76, 82), ("Matched", 78, 83)):
        result[arm] = []
        for world in R.DESTINATIONS:
            for i in range(12):
                mid = None if i < 7 else init+2
                result[arm].append(dict(world=world, before=init, mid=mid, after=final,
                                        kept_before=init, kept_mid=mid, kept_after=final-1))
    return result


def test_difference_of_exits_is_distinct_from_change_in_score():
    x = R.means(fixtures())["Breakout"]
    assert x["after"]["n"] == 12 and x["mid"]["n"] == 5
    assert x["after"]["vs_one"] == 3 and x["kept_after"]["vs_keep"] == 1
    assert x["change"]["Matched"] == 5 and x["kept_change"]["vs_one"] == 13
    assert x["after"]["material_vs_one"] and not x["after"]["material_vs_keep"]
    assert x["before"]["vs_one"] == -10


def test_missing_visit_or_nonfinite_probe_rejected():
    visits = fixtures()
    for a in visits.values():
        a.pop()
    with pytest.raises(ValueError):
        R.means(visits)
    visits = fixtures()
    visits["Matched"][0]["after"] = np.nan
    with pytest.raises(ValueError):
        R.means(visits)


def test_promote_only_for_material_gain_on_primary_measure_and_safe_floors():
    assert R.verdict(dict(advance=True), dict(vs_one=3., vs_keep=-1.))
    assert not R.verdict(dict(advance=False), dict(vs_one=4.))
    assert not R.verdict(dict(advance=True), dict(vs_one=2.999, vs_keep=7.))
    assert not R.verdict(dict(advance=True), dict(vs_one=-4.))
