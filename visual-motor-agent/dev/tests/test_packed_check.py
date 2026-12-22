"""Task 00310. Exercise packed state, a tiny CPU optimizer replay, and the decision rules."""
import json

import numpy as np
import pytest
import torch

import packed_check as P


def test_recheck_winning_rate():
    def arm(k, at):
        return dict(lr=P.R.RATES[k], rows={str(t): dict(auto=dict(joint=85, D=85 if t>=at else 0,
                                                                Discs=55), passed=t>=at)
                                         for t in P.R.SAVES})
    info = dict(arms={k: arm(k, 12000) for k in P.R.RATES}, preferred="Triple", advance=True)
    assert P.rate_choice(info) == ("Triple", .00009)
    info["arms"]["Ten"] = arm("Ten", 6000)
    with pytest.raises(ValueError):
        P.rate_choice(info)
    info["preferred"] = "Ten"
    assert P.rate_choice(info) == ("Ten", .00030)
    info["advance"] = False
    with pytest.raises(ValueError):
        P.rate_choice(info)


def test_idle_values_moments_mask_and_clocks():
    ids = np.array([0, 3], np.int64)
    old = (np.ones((3, 2), np.float32), np.ones((3, 2, 2), np.float32), np.zeros(3, np.int64))
    new = dict(indices=ids, values=old[0].copy(), moments=old[1].copy(), steps=np.array([0, 469, 0]))
    new["values"][1] += .1
    new["moments"][1] += .2
    P.snapshot(new, ids, new["steps"], old)
    for k in ("moments", "values"):
        bad = dict(new)
        bad[k] = bad[k].copy()
        bad[k][0] += .2
        with pytest.raises(AssertionError):
            P.snapshot(bad, ids, new["steps"], old)
    with pytest.raises(AssertionError):
        P.snapshot(new, ids, old[2], old)
    with pytest.raises(AssertionError):
        P.snapshot(new, ids+1, new["steps"], old)
    new["moments"][1, 1] = -1
    with pytest.raises(ValueError):
        P.snapshot(new, ids, new["steps"], old)


class Toy(torch.nn.Linear):
    def ahead_block(self, z):
        return self(z[:, -2:])


class Codec:
    def codes(self, images):
        return images.float().reshape(1, -1, 4, 1, 1).mean(2)/255

    def paint(self, z):
        return z.repeat_interleave(4, 1)


def test_replay_restores_shared_matrix_and_loads_selected_bias_state():
    base = dict(weights=torch.tensor([.2, -.5]), moments=torch.zeros(2, 2))
    state = np.array([.3], np.float32), np.array([[.03], [.04]], np.float32), np.int64(39)
    movie = np.full((35, 1, 1), 255, np.uint8)
    v, m, losses = P.replay(Codec(), Toy(1, 1), base, np.array([1]), state, movie, .01, "cpu")
    # Each all-white clip has code one. Optimize only the bias with a fixed slope of .2.
    bias = torch.nn.Parameter(torch.tensor([.3]))
    opt = torch.optim.AdamW([bias], lr=.01, weight_decay=0.)
    opt.state[bias] = dict(step=torch.tensor(39.), exp_avg=torch.tensor([.03]),
                           exp_avg_sq=torch.tensor([.04]))
    for pair in losses:
        term = (1+(.2+bias)-1).square()
        np.testing.assert_allclose(pair, term.item(), atol=1.e-6)
        (2*term).sum().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    np.testing.assert_allclose(v, bias.detach().numpy(), atol=1.e-6)
    for i, k in enumerate(("exp_avg", "exp_avg_sq")):
        np.testing.assert_allclose(m[i], opt.state[bias][k].numpy(), atol=1.e-6)
    torch.testing.assert_close(base["weights"], torch.tensor([.2, -.5]))
    assert len(losses) == 4 and not base["moments"].any()


def test_rate_forecast_permutation_and_forced_scores(tmp_path):
    parent = tmp_path/"rate"
    parent.mkdir()
    path = tmp_path/"test_500.npz"
    metrics = ("pct", "A", "D", "pairs", "Discs")
    ref = dict(First=dict.fromkeys(metrics, 0), Second=dict.fromkeys(metrics, 1))
    (parent/"test_500.json").write_text(json.dumps(ref))
    rows = dict(First=ref["Second"], Second=ref["First"], Third=ref["First"])
    data = {w+k: np.array([3, 7]) for w in P.WORLDS for k in ("_pixels", "_sample", "_loss")}
    np.savez(parent/path.name, **data)
    packed = {k: v[[1, 0, 0]] for k, v in data.items()}
    np.savez(path, **packed)
    P.match_rate(path, parent, rows)
    packed["D_sample"][0] = 3
    np.savez(path, **packed)
    with pytest.raises(AssertionError):
        P.match_rate(path, parent, rows)


def test_decisions_include_all_readings_and_detect_temporary_recovery():
    chosen = np.repeat([0, 1, 2, 0], [192, 480, 480, 480])
    def rows(joint, d):
        return {str(t): dict(auto=dict(joint=joint, A=85, D=88, Discs=55, poison=60),
                             choices={}, passed=t>=24000,
                             forced=[dict(D=d if P.AFTER <= t <= 576000 else 80)]) for t in P.SAVES}
    full = P.W.summarize(rows(85, 87), chosen)
    guard = P.summarize(rows(80, 87), chosen, full)
    spread = P.summarize(rows(65, 50), chosen, full)
    arms = dict(Spread=spread, Guard=guard)
    result = P.decision(arms, [699], "Triple")
    assert result["advance"] and result["destructive"] and result["gain"] == -5
    spread["rows"]["360000"]["forced"][0]["D"] = 80
    assert not P.decision(arms, [699], "Triple")["destructive"]
    guard["gain"] = -5.01
    assert not P.decision(arms, [699], "Triple")["advance"]
    missed = rows(85, 87)
    missed["350000"]["passed"] = False
    arms["Guard"] = P.summarize(missed, chosen, full)
    assert not P.decision(arms, [699], "Triple")["advance"]
