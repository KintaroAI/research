"""CPU checks of causal features, restricted routing and per-branch Adam."""
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

import priming_cache as C
import priming_model as M


def batch(n, seed=1):
    rng = torch.Generator().manual_seed(seed)

    def draw(*shape):
        return torch.randn(n, *shape, generator=rng)*.15

    return dict(p=draw(16, 128), z=draw(6, 16, 64), h=draw(16, 384),
                clock=torch.randint(25, (n, 2), generator=rng), route=draw(16, 64))


def test_causal_clock_including_partial_evidence():
    time = torch.arange(-23, 1)
    signals = [(time+age)//7 for age in range(7)] + [
        time*0, (time >= -4).long(), time]
    frames = torch.stack(signals).byte()[:, :, None, None].expand(-1, -1, 64, 64)
    expected = [[a, 7] for a in range(7)]+[[24, 24], [4, 24], [0, 1]]
    assert C.timing(frames).tolist() == expected
    with pytest.raises(ValueError):
        C.timing(torch.cat([frames, frames[:, :8]], dim=1))


def test_cache_layout_and_association_rejects_ties_and_incomplete_clips():
    # Three runs U,V,W. Successive grids move the same vector one slot right.
    u = torch.eye(64)[:16]
    v, w = u.roll(1, 0), u.roll(2, 0)
    z = torch.stack((u, u, v, v, w, w))[None].repeat(4, 1, 1, 1)
    z[1, :2] = 0.             # All matches for an earlier source tie.
    z[2, -1] = v              # Copy is perfect. An association cannot help.
    video = torch.arange(24).div(8, rounding_mode="floor").byte()[None].repeat(4, 1)
    video[3, 5:8] = 5         # No whole four-frame clip between changes 5 and 8.
    video = video[..., None, None].expand(-1, -1, 64, 64)
    hidden = torch.arange(4*32*192, dtype=torch.float32).view(4, 32, 192)
    output = torch.nn.Identity()

    def predict(history):
        return output(hidden)[..., :64].reshape(4, 2, 16, 64).transpose(2, 3).reshape(4, 2, 64, 4, 4)

    codes = z.transpose(2, 3).reshape(4, 6, 64, 4, 4)
    codec = SimpleNamespace(codes=lambda x: codes)
    predictor = SimpleNamespace(out=output, ahead_block=predict)
    data = C.features(codec, predictor, video)
    assert not output._forward_pre_hooks
    torch.testing.assert_close(data["z"], z)
    torch.testing.assert_close(C.grid(data["p"]), codes[:, -1:]+predict(codes))
    expected = hidden.reshape(4, 2, 16, 192).transpose(1, 2).reshape(4, 16, 384)
    torch.testing.assert_close(data["h"], expected)
    score = ((2/64)/(2/64+1.e-6))**2
    torch.testing.assert_close(data["route"][0], w.roll(1, 0)*score)
    assert not data["route"][1:].any()


def test_arm_feature_masks_and_zero_corrections():
    model = M.Branches("cpu")
    data = batch(3)
    data["clock"][0] = 24
    for arm in M.ARMS:
        features = model.inputs(data, arm)
        assert features.shape == (3, 16, M.WIDTH)
        p, last, clock, route, trace = features.split([128, 64, 50, 64, 320], dim=2)
        assert torch.equal(p, data["p"]) and torch.equal(last, data["z"][:, -1])
        if arm == "Plain":
            assert not clock.any()
        else:
            expect = F.one_hot(data["clock"], num_classes=25).flatten(1)*3.
            torch.testing.assert_close(clock, expect[:, None].expand_as(clock))
        if arm in ("Plain", "Clock"):
            assert not route.any() and not trace.any()
        else:
            assert torch.equal(route, data["route"])
            z = data["z"]
            expected = torch.cat([(z[:, i]-z[:, i-1])*.8**(5-i) for i in range(1, 6)], -1)
            torch.testing.assert_close(trace, expected)
        pred, weights, gains = model(data, arm)
        assert pred.shape == (3, 16, 128) and torch.equal(pred, data["p"])
        assert weights.shape == gains.shape == (3, 16, 4)
        if arm in ("Plain", "Clock", "Trace"):
            assert (gains == .25).all()
        else:
            assert torch.equal(weights, gains)
        # The cache also stores training labels, which cannot affect prediction.
        extended = dict(data, target=torch.full_like(pred, torch.nan), pixels=None)
        assert torch.equal(features, model.inputs(extended, arm))
        assert torch.equal(weights, model(extended, arm)[1])


def test_competition_shares_and_selection():
    logits = torch.tensor([1., -1., 0., 2.], requires_grad=True)
    hard = torch.zeros(4)
    hard[[0, 3]] = torch.softmax(logits.detach()[[0, 3]], dim=0)
    actual = M.gate(logits)
    torch.testing.assert_close(actual, .9*hard+.1*torch.softmax(logits, dim=0))
    assert (actual > 0).all()
    actual[3].backward()
    assert (logits.grad != 0).all()
    weights = torch.tensor([[.60, .10, .20, .10], [.10, .34, .51, .05]])
    tiles = torch.repeat_interleave(weights, torch.tensor([6, 10]), dim=0)
    assert M.choose(tiles[None]).tolist() == [True, False, True, False]


def test_priming_swaps_only_preceding_context():
    model = M.Branches("cpu")
    data = batch(2)
    # Make the last two clips identical across rows, so current evidence and
    # trust agree. The only gate difference comes from the first four clips.
    data["z"][1, 4:] = data["z"][0, 4:]
    with torch.no_grad():
        model.down.copy_(torch.randn(model.down.shape, generator=torch.Generator().manual_seed(4))*.05)
    donor = torch.tensor([1, 0])
    pred, original, _ = model(data, "Primed")
    wrong, swapped, _ = model(data, "Primed", intervention=(donor, 0))
    torch.testing.assert_close(swapped, original.flip(0))
    assert not torch.equal(original, swapped) and not torch.equal(wrong, pred)
    assert torch.equal(wrong, model(data, "Primed", fixed=swapped)[0])
    assert torch.equal(pred, model(data, "Primed", intervention=(donor, 5))[0])
    assert torch.equal(pred, model(data, "Primed", intervention=(torch.arange(2), 0))[0])
    erased = model(data, "Primed", erase=True)
    assert torch.equal(erased[0], model(data, "Routed")[0])
    assert torch.equal(erased[1][0], erased[1][1])
    assert torch.equal(model(data, "Primed", "Uniform")[0], model(data, "Trace")[0])
    # The wrong message retains only the first two donor terms after three
    # new observations. Neither row may use the sixth clip in its prior.
    z = data["z"]
    terms = []
    for i in range(6):
        diff = z[:, i]-z[:, max(i-1, 0)]
        logits = model.sense(torch.cat([z[:, i], diff], -1))
        if i < 5:
            msg = (logits.softmax(-1)-.25) @ model.successor
            terms.append((msg[donor] if i < 2 else msg)*.8**(4-i))
    prior = 2*torch.tanh(sum(terms))
    trust = torch.exp(-3*diff.square().mean(-1, keepdim=True))
    assert prior.abs().max() <= 2
    torch.testing.assert_close(model(data, "Primed", intervention=(donor, 3))[1],
                               M.gate(logits+trust*prior))


@pytest.mark.parametrize("policy", M.POLICIES)
def test_adam_against_per_branch_torch_adam(policy):
    """Reuse the same moment history while changing rates and restricting updates."""
    model = M.Branches("cpu")
    optimizer = M.Adam(model)
    branches = {"up", "down", "bias"}
    shared = {"head", "offset"}
    # Separate Parameters let torch skip idle branches (grad=None), including
    # their own moments and private step count, even if momentum is nonzero.
    refs = {}
    for name, param in model.named_parameters():
        parts = param.unbind() if name in branches else [param]
        for i, part in enumerate(parts):
            refs[name, i] = torch.nn.Parameter(part.detach().clone())
    reference = torch.optim.Adam([dict(params=[p], key=key) for key, p in refs.items()],
                                 lr=1.e-3, foreach=False)
    for tick in range(7):
        calibration = tick < 3
        phase = None if calibration else policy
        data = batch(10 if calibration else 1, seed=tick+20)
        model.zero_grad(set_to_none=True)
        pred, weights, _ = model(data, "Primed", phase)
        (pred-data["p"].flip(2)).square().mean().backward()
        winners = weights.detach().sum((0, 1)).argsort()[-2:].tolist()
        frozen = {}
        for group in reference.param_groups:
            name, i = group["key"]
            p = refs[name, i]
            param = model.get_parameter(name)
            if name in branches:
                learn = calibration or not policy.endswith("Masked") or i in winners
                value, grad = param[i], param.grad[i]
            else:
                learn = not calibration if name in shared else calibration or policy.startswith("Gated")
                value, grad = param, param.grad
            group["lr"] = 1.e-3 if calibration else (7.5e-6 if name in shared else 3.e-5)
            p.grad = grad.clone() if learn else None
            if not learn:
                state = optimizer.state[name]
                frozen[name, i] = [x.detach().clone() for x in
                                   (value, *(s[i] if name in branches else s for s in state))]
        reference.step()
        optimizer.step("Primed", weights, phase)
        for (name, i), p in refs.items():
            param = model.get_parameter(name)
            actual = [param, *optimizer.state[name]]
            if name in branches:
                actual = [x[i] for x in actual]
            value, first, second, step = actual
            if (name, i) in frozen:
                for got, old in zip(actual, frozen[name, i], strict=True):
                    assert torch.equal(got, old)
            torch.testing.assert_close(value, p, rtol=1.e-5, atol=2.e-7)
            if p in reference.state:
                state = reference.state[p]
                assert step.item() == state["step"].item()
                torch.testing.assert_close(first, state["exp_avg"], rtol=1.e-5, atol=1.e-10)
                torch.testing.assert_close(second, state["exp_avg_sq"], rtol=1.e-5, atol=1.e-12)
            else:
                assert step.item() == 0 and not first.any() and not second.any()
