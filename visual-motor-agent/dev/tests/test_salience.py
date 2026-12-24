"""Task 00418. Parameter ranking, truly inactive state and retention comparisons."""
import numpy as np
import pytest
import torch

import salience as train
import salience_scores as scores


def test_rank_uses_abs_of_product_at_current_weights_and_current_gradient():
    w = torch.tensor([0., 2., 1., -.5, 1., 12.])
    g = torch.tensor([100., -4., 1., 10., 0., .01])
    keep, low, high = train.selection("Top", w, g, 2)
    assert keep.tolist() == [False, True, False, True, False, False]
    assert low == 5 and high == 1
    assert train.selection("Dense", w, g, 2)[0].all()
    with pytest.raises(ValueError):
        train.selection("Other", w, g, 2)


def test_random_is_independent_of_gradient_and_rotates():
    w = torch.arange(100, dtype=torch.float32)
    torch.manual_seed(1)
    first = train.selection("Random", w, w, 10)[0]
    second = train.selection("Random", w, w, 10)[0]
    torch.manual_seed(1)
    copy = train.selection("Random", -w, w.flip(0), 10)[0]
    assert first.sum() == second.sum() == 10
    assert torch.equal(first, copy) and not torch.equal(first, second)


def test_adam_matches_individual_optimizers_paused_on_every_inactive_step():
    base = torch.tensor([.012, -.13, .011, .001])
    opt = train.LocalAdam(base.clone())
    parts = [torch.nn.Parameter(v.clone()) for v in base]
    ref = torch.optim.AdamW(parts, lr=train.LR, weight_decay=0.)
    old_mask = opt.mask.clone()
    for t in range(41):
        mask = (torch.arange(4)+t) % 3 != 0
        g = torch.sin(torch.arange(4)+.4*t)
        snap = [x.clone() for x in (opt.weights, opt.m, opt.v, opt.steps)]
        for i, p in enumerate(parts):
            p.grad = g[i] if mask[i] else None
        ref.step()
        assert opt.advance(g, mask) == (mask & old_mask).sum()
        old_mask = mask
        for x, before in zip((opt.weights, opt.m, opt.v, opt.steps), snap, strict=True):
            assert torch.equal(x[~mask], before[~mask])
        for i, p in enumerate(parts):
            if p not in ref.state:
                assert opt.steps[i] == 0
                continue
            state = ref.state[p]
            assert opt.steps[i] == state["step"]
            torch.testing.assert_close(opt.weights[i], p, rtol=1e-6, atol=1e-8)
            torch.testing.assert_close(opt.m[i], state["exp_avg"])
            torch.testing.assert_close(opt.v[i], state["exp_avg_sq"])


def test_overlap_uses_active_set_as_denominator():
    masks = [np.array(m, dtype=bool) for m in ([1, 1, 0, 0], [0, 1, 1, 0], [1, 1, 0, 0])]
    assert scores.exit_overlap(masks, 1) == 50
    assert scores.exit_overlap(masks, 2) == 100


def test_role_of_final_world_and_conjunction_of_protection_and_cost():
    def result(t):
        return {"pct": {key: t/1000 for key in scores.METRICS}}
    probes = {arm: {str(t): {"Full": result(t), "Sparse": result(t//2)} for t in train.SAVES}
              for arm in train.ARMS}
    rows = scores.study(probes)
    assert rows["Random"]["Breakout"]["A"] == 54
    assert rows["Top10"]["A"]["food"] == 26
    assert rows["Dense"]["Discs"]["ball"] == 50
    assert rows["Top"]["gaps"]["A"]["practiced"]["A"] == 28
    assert rows["Top"]["gaps"]["A"]["before_return"]["A"] == 32
    assert rows["Dense"]["gaps"]["Breakout"]["before_return"]["ball"] == 34
    assert not scores.decision(rows)["useful"]
    rows["Top"]["Breakout"]["A"] += 5
    assert not scores.decision(rows)["useful"]  # Same drop.
    rows["Top"]["drop"] = rows["Dense"]["drop"] - .25
    assert scores.decision(rows)["useful"]
    rows["Top"]["Breakout"]["paddle"] -= 5.1
    assert not scores.decision(rows)["useful"]
