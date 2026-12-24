"""A fixed step size, long-lived clocks and phase-aligned decisions for vm-00404."""
import json

import numpy as np
import pytest
import torch

import ratecontrol as R
import ratecontrol_scores as S
import salience


def test_schedule_and_rates():
    assert R.SAVES[:32] == salience.SAVES
    assert R.SAVES == tuple(sorted(set(R.SAVES))) and len(R.SAVES) == 67
    assert R.SAVES[-12:] == tuple(range(978000, 1000001, 2000))
    assert set(range(60000, 960001, 60000)).issubset(R.SAVES)
    for t in (240000, 480000, 720000, 960000):
        assert {t-4000, t-2000, t}.issubset(R.SAVES)
    for t in S.LATE:
        assert {t+d for d in (-4000, -2000, 0, 2000, 4000)}.issubset(R.SAVES)
    assert R.RATES["Random"] == 3e-5 == salience.LR
    assert R.RATES["Dense"] == pytest.approx(3e-5*1.19480658049/3.88867446330, rel=1e-10)


def test_ordinary_step_size_and_moments():
    # Identical gradients should produce exactly the same internal state at either rate.
    full = salience.LocalAdam(torch.zeros(8))
    slow = salience.LocalAdam(torch.zeros(8), lr=R.RATES["Dense"])
    for i in range(1, 8):
        for opt in (full, slow):
            opt.advance(torch.arange(1, 9)*float(i), torch.ones(8, dtype=torch.bool))
    for attr in ("steps", "m", "v"):
        assert torch.equal(getattr(full, attr), getattr(slow, attr))
    assert (full.weights < 0).all()
    torch.testing.assert_close(slow.weights, full.weights*(slow.lr/full.lr), rtol=1e-6, atol=0)


def test_long_clocks_and_incorrect_budget(tmp_path):
    for part in ("masks", "weights", "clocks"):
        (tmp_path/part).mkdir()
    opt = salience.LocalAdam(torch.zeros(8))
    opt.mask[:] = True
    opt.steps[:] = 960000-31
    with pytest.raises(ValueError, match="optimizer clocks"):
        R.snapshot(tmp_path, 960000, opt, 7)
    R.snapshot(tmp_path, 960000, opt, 8)
    with np.load(tmp_path/"clocks/960000.npz") as a:
        assert a["steps"].dtype == np.int32 and (a["steps"] == 959969).all()
    assert json.loads((tmp_path/"state_960000.json").read_text())["steps"] == 959969
    assert np.load(tmp_path/"masks/960000.npy").tolist() == [255]


def mock_probes():
    def counts():
        return {"counts": {k: {"hits": n} for k, n in S.TOTALS.items()}}
    return {str(t): {"Full": counts(), "Copy": counts()} for t in R.SAVES}


def test_observation_pairs_and_before_return():
    probes = mock_probes()
    for t in R.SAVES:
        probes[str(t)]["Full"]["counts"]["A"]["hits"] = t//1000
    result = S.phase_scores(probes, S.LATE)
    for world, k in zip(S.WORLDS, (986, 988, 990), strict=True):
        assert result["after"][world]["A"] == 100*k/14336
        assert result["before"][world]["A"] == 100*(k+4)/14336
    assert result["drop"] == pytest.approx(-200/14336)
    assert set(S.phase_scores(probes, S.FIRST)["before"]) == {"Discs"}


@pytest.mark.parametrize("source", ["Full", "Copy"])
def test_require_both_ball_tests_and_both_letter_means(source):
    p = mock_probes()
    for mode in ("Full", "Copy"):
        p["4000"][mode]["counts"]["ball"]["hits"] = 6 if mode == source else 0
    for t in ("990000", "996000"):
        p[t]["Full"]["counts"]["ball"]["hits"] = 107
    assert S.traits(p)["joint"]
    for t in ("990000", "996000"):
        p[t]["Full"]["counts"]["ball"]["hits"] = 106
        assert not S.traits(p)["acquired"] and not S.traits(p)["joint"]
        p[t]["Full"]["counts"]["ball"]["hits"] = 107
    for t in ("984000", "998000"):
        p[t]["Full"]["counts"]["A"]["hits"] = 0
        assert not S.traits(p)["retained"] and not S.traits(p)["joint"]
        p[t]["Full"]["counts"]["A"]["hits"] = 14336
    assert S.traits(p)["joint"]


@pytest.mark.parametrize("name", R.ARMS)
def test_retention_comparison_needs_all_three_conditions(name):
    other = next(a for a in R.ARMS if a != name)
    def score(after, before, drop):
        return {"late": {"after": {"Breakout": {"A": after}},
                         "before": {"A": {"A": before}}, "drop": drop}}
    for triple, winner in (((85, 82, 1), name), ((84.99, 82, 1), None), ((85, 80, 1), None),
                           ((85, 82, 2), None), ((85, 79, 1), None)):
        both = {name: score(*triple), other: score(80, 80, 2)}
        assert S.compare(both)["retention_winner"] == winner


@pytest.mark.parametrize("ratio, matched", [(0.79, False), (0.8, True), (1.2, True), (1.21, False)])
def test_calibration_uses_full_first_visit(ratio, matched):
    base = dict(first_500=2., first_visit=1., late_mean=3., full_run=4.)
    moves = dict(Random=base, Dense=dict(base, first_visit=ratio, late_mean=30.))
    assert S.calibration(moves)["similar"] is matched
    assert S.calibration(moves)["dense_over_random"]["late_mean"] == 10.
