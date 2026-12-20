"""Task 00220. Test the control-first design and the margin against Plain."""
from fractions import Fraction as Q

import pytest

import spare_eval as S
import spare_recount as I


def scores():
    return {(r, step, d, p): S.R.FLOORS[d]
            for r in S.P.SPECS for step in S.F.steps(r) for d in S.P.ROUTES
            for p in ("selected", d)}


def test_control_and_paired_advantage():
    rates = scores()
    r = dict(Plain=False, Novel=True)
    for seed in (1, 2):
        for t in S.P.CHECKPOINTS[-2:]:
            rates[f"Novel_s{seed}", t, "orbit", "selected"] += Q(3, 100)
    control = S.decide(rates, {}, True)
    assert control["skill"] == {"Known": True}
    assert control["trials"]["Known_s1"]["first_square"]["orbit"] == S.P.BRANCH
    full = S.decide(rates, r, False)
    assert full["success"] == r and full["novelty_advantage"]
    rates["Novel_s1", 340000, "orbit", "selected"] -= Q(1, 1000)
    assert not S.decide(rates, r, False)["novelty_advantage"]


def test_weak_control_limits_claim_even_if_automatic_meets_its_floor():
    rates = scores()
    rates["Known_s1", 340000, "orbit", "selected"] = 0
    data = S.decide(rates, dict(Plain=True, Novel=True), False)
    assert data["skill"] == dict(Plain=True, Known=False, Novel=True)
    assert data["success"] == dict(Plain=False, Novel=False)
    assert not data["novelty_advantage"]


def test_immutable_first_stage():
    data = {k: {"Known_s1": [1]} for k in ("scores", "paths", "routing", "trials", "skill")}
    S.match_control(data, data)
    with pytest.raises(ValueError, match="Changed control"):
        S.match_control(dict(data, paths={"Known_s1": [2]}), data)


def test_recount_stages(monkeypatch):
    def check(out, mixed, *, runs, mask, filename):
        assert mask == S.F.MASK_HASH
        assert set(runs) == set(S.P.CONTROL if "control" in filename else S.P.SPECS)
        return sum(len(t) for _, _, t in runs.values()) * 12
    monkeypatch.setattr(I, "check", check)
    assert I.recount(None, None, True) == 216
    assert I.recount(None, None, False) == 600
