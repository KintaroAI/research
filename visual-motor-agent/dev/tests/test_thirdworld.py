"""Task 00416. Three contestants, pure windows, episode cuts and independent decisions."""
import numpy as np

from thirdworld import ORDER, plans
from thirdworld_scores import allocation, verdict


def test_both_parents_only_saw_discs_and_letters():
    p, q = plans()
    assert ORDER == ("Discs", "A", "Breakout")
    assert p[:1920] == q[:1920] and len(p) == len(q) == 1944
    for plan, last in ((p, "A"), (q, "Discs")):
        assert all(w == last for w, _ in plan[1920:])
        assert {w for w, _ in plan} == {"Discs", "A"}
        assert len(set(plan)) == len(plan)


def test_breakout_begins_at_tick_4001_and_first_pure_update_at_4032():
    origin = np.arange(40, 59993, 16)
    at = np.searchsorted(origin+8, 4000)
    ids = np.tile([0, 1, 2], (len(origin), 1))
    ids[at+1:] = [0, 2, 1]
    after = ids[:, :2].copy()
    after[at] = [0, 2]
    errors = np.tile([0., 1., 2.], (len(origin), 1))
    errors[at] = [0., 2., 1.]
    writes = np.tile([0, 1], (59969, 1))
    writes[4001-32:] = [0, 2]
    summary = allocation(dict(ids=ids, errors=errors, after=after, writes=writes, origin=origin),
                         np.array([0, 1]))
    assert summary["prearrival"]["counts"][2] == 0
    assert summary["breakout_all"]["first_update"] == 4001
    assert summary["breakout_visits"][0]["first_update"] == 4032
    assert summary["first_visit"][0]["counts"][2] == 469
    assert summary["breakout_all"]["counts"][2] == 20000
    assert summary["worlds"]["Breakout"]["late"]["counts"][2] == 5907
    assert summary["worlds"]["Breakout"]["pure"]["pct_seats"] == 50
    assert summary["worlds"]["Breakout"]["pure"]["pct_ticks"] == 100
    assert summary["continuous_A"]["ticks"] == 40*469
    assert summary["board_change"]["ticks"] == 30*31
    assert len(summary["all"]["counts"]) == 3


def test_acquisition_does_not_imply_leading_or_sustained_training():
    def score(h):
        return {"counts": {"ball": {"hits": h, "n": 1005}}}
    def row(*hits):
        return {"Copy": score(6), "forced": [score(h) for h in hits]}
    tests = {4000: row(0, 8, 2), 54000: row(106, 109, 107), 60000: row(107, 109, 110)}
    training = {"worlds": {"Breakout": {"late": {"counts": [5907, 2954, 2953], "ticks": 5907}}}}
    result = verdict(tests, training)
    assert not result["sustained"]
    assert not result["skills"]["P1"]["acquired"]
    assert result["skills"]["P2"]["acquired"]
    assert result["skills"]["New"]["acquired"]
    assert result["skills"]["New"]["leads"] == [False, True]
    assert not result["skills"]["New"]["best"]
