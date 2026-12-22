"""CPU invariants for the recurrent readout and private branch optimizer clocks."""
import pytest
import torch
from torch.nn import functional as F

import loop_model as M


def batch(lengths=(6, 8, 11, 6), width=11, seed=7):
    n = len(lengths)
    rng = torch.Generator().manual_seed(seed)
    def draw(*shape):
        return torch.randn(n, *shape, generator=rng)*.2
    z = draw(width, 16, 64)
    length = torch.tensor(lengths)
    z[torch.arange(width) < width-length[:, None]] = 0
    return dict(z=z, length=length, h=draw(16, 384), p=draw(16, 128),
                clock=torch.randint(25, (n, 2), generator=rng))


def activate(model):
    with torch.no_grad():
        model.down.copy_(torch.randn(model.down.shape, generator=torch.Generator().manual_seed(11))*.05)


@pytest.mark.parametrize("arm", ("Delay", "Memory", "Budget", "Fatigue"))
def test_initial_budget_and_no_target_or_padding_leaks(arm):
    model = M.Loop(arm, "cpu")
    x = batch()
    y, weights = model(x)
    assert y.shape == (4, 16, 128) and torch.equal(y, x["p"])
    assert weights.shape == (4, 16, 4)
    assert (weights >= 0).all()
    torch.testing.assert_close(weights.sum(-1), torch.ones(4, 16))
    budget = 2 if arm in ("Budget", "Fatigue") else 4
    assert (weights.count_nonzero(-1) == budget).all()
    activate(model)
    pred, route = model(x)
    changed = dict(x, z=x["z"].clone(), target=torch.full_like(pred, torch.nan), pixels=None)
    changed["z"][torch.arange(11) < 11-x["length"][:, None]] = -12.
    y2, w2 = model(changed)
    torch.testing.assert_close(y2, pred, rtol=0, atol=0)
    torch.testing.assert_close(w2, route, rtol=0, atol=0)

    # Processing a later batch cannot leave either recurrent state or fatigue.
    model(batch(seed=147))
    assert torch.equal(model(x)[0], pred)


def test_delay_window_and_ordered_memory_with_erasure_and_swap():
    # Swapping U and V in adjacent rows leaves the final six clips unchanged.
    data = batch((9, 9, 11, 11))
    for value in data.values():
        value[1::2] = value[::2].clone()
    for row, start in ((1, 3), (3, 1)):
        data["z"][row, start:start+2] = data["z"][row, start:start+2].flip(0)
    delay = M.Loop("Delay", "cpu")
    activate(delay)
    y, w = delay(data)
    assert torch.equal(y[::2], y[1::2])
    assert torch.equal(w[::2], w[1::2])
    donor = torch.arange(4) ^ 1
    for arm in ("Memory", "Budget", "Fatigue"):
        model = M.Loop(arm, "cpu")
        activate(model)
        y, w = model(data)
        assert not torch.equal(y[::2], y[1::2])
        short, sw = model(data, short=True)
        assert torch.equal(short[::2], short[1::2])
        truncated = dict(data, z=data["z"][:, -6:], length=torch.full((4,), 6))
        y6, w6 = model(truncated)
        torch.testing.assert_close(short, y6)
        torch.testing.assert_close(sw, w6)
        # The readout receives the donor state, with original routing retained.
        swapped, gains = model(data, swap=True)
        assert torch.equal(gains, w)
        original = model(data, fixed=w[donor])[0]
        torch.testing.assert_close(swapped, original[donor])
        assert not torch.equal(swapped, y)


def test_gru_in_time_order_and_previous_votes_only():
    model = M.Loop("Fatigue", "cpu")
    # Validate against a torch GRUCell on each row without any left padding.
    cell = torch.nn.GRUCell(64, 32)
    with torch.no_grad():
        cell.weight_ih.copy_(model.input_gate.weight)
        cell.bias_ih.copy_(model.input_gate.bias)
        cell.bias_ih[32:64] += 1.
        cell.weight_hh.copy_(model.state_gate.weight)
        cell.bias_hh.zero_()
    data = batch((6, 7, 11, 19), width=19)
    z, lengths = data["z"], data["length"]
    state, usage = model.remember(z, lengths, off=False)
    assert state.shape == (4, 16, 32) and usage.shape == (4, 1, 4)
    assert state.requires_grad and not usage.requires_grad
    expected = []
    for i, length in enumerate(lengths):
        h, cost = torch.zeros(16, 32), torch.zeros(1, 4)
        for j, image in enumerate(z[i, -length:]):
            h = cell(F.layer_norm(image, (64,)), h)
            logits = model.sense(torch.cat((image, h), -1)).tanh() - 4.*cost
            pair = logits.mean(0).argsort()[-2:]
            votes = torch.zeros_like(logits)
            votes[:, pair] = logits[:, pair].softmax(-1)
            if j < length-1:
                cost = .65*cost + .35*votes.mean(0, keepdim=True)
        torch.testing.assert_close(h, state[i])
        torch.testing.assert_close(cost, usage[i])
        expected.append(votes)
    torch.testing.assert_close(model(data)[1], torch.stack(expected))
    budget = M.Loop("Budget", "cpu")
    # Same initialization and sparse routing, excluding the usage penalty.
    activate(model)
    activate(budget)
    assert not torch.equal(model(data)[1], budget(data)[1])
    for got, ref in zip(model(data, off=True), budget(data), strict=True):
        assert torch.equal(got, ref)


def test_selection_is_per_window_and_sparse_readout_matches_full_with_same_gains():
    sparse = M.Loop("Budget", "cpu")
    dense = M.Loop("Memory", "cpu")
    activate(sparse)
    dense.load_state_dict(sparse.state_dict())
    # Local winner 3 is not in the two winning mean scores of window 0.
    logits = torch.tensor([[2., 1., -1., -1.], [-1., 2., 1., -1.]]).repeat_interleave(16, 0)
    logits = logits.view(2, 16, 4)
    logits[0, 0, 3] = 4.
    w = sparse.compete(logits)
    assert M.active(w).tolist() == [True, True, True, False]
    assert M.leaders(w).tolist() == [0, 1]
    assert (w[0, :, 2:] == 0).all() and (w[1, :, [0, 3]] == 0).all()
    data = batch((8, 9))
    y, actual = sparse(data, fixed=w)
    ref, _ = dense(data, fixed=w)
    assert torch.equal(w, actual)
    torch.testing.assert_close(y, ref)
    y.square().mean().backward()
    ref.square().mean().backward()
    for name in ("up", "bias", "down"):
        got = sparse.get_parameter(name).grad
        assert not got[3].any()
        torch.testing.assert_close(got, dense.get_parameter(name).grad)


def test_adam_with_activations_pauses_and_resumption():
    model = M.Loop("Budget", "cpu")
    activate(model)
    # Program a gate responsive to the first four channels, to force different
    # active pairs without ever altering the optimizer or passing a fixed route.
    with torch.no_grad():
        model.sense.weight.zero_()
        model.sense.weight[:, :4].copy_(torch.eye(4))
        model.sense.bias.zero_()
    opt = M.Adam(model)
    branches = ("up", "bias", "down")
    # Independent torch Parameters give each branch a private Adam clock.
    refs = {}
    for name, value in model.named_parameters():
        for i, v in enumerate(value.unbind() if name in branches else [value]):
            refs[name, i] = torch.nn.Parameter(v.detach().clone())
    adam = torch.optim.Adam([dict(params=[p], key=k) for k, p in refs.items()],
                            lr=.0015, foreach=False)
    for t, pair in enumerate(((0, 1), (2, 3), (1, 3), (0, 2), (2, 3), (2, 3), (0, 1))):
        adapting = t >= 3
        data = batch((7,) if adapting else (8, 10), seed=t+12)
        data["z"][:, -1, :, :4] = -1.
        data["z"][:, -1, :, list(pair)] = 1.
        model.zero_grad(set_to_none=True)
        pred, w = model(data)
        assert M.active(w).nonzero().flatten().tolist() == list(pair)
        pred.square().mean().backward()
        frozen = {}
        for group in adam.param_groups:
            name, i = group["key"]
            shared = name in ("head", "offset")
            param = model.get_parameter(name)
            values = [param, *opt.state[name]]
            learn = adapting or not shared
            grad = param.grad
            if name in branches:
                learn = i in pair
                values = [v[i] for v in values]
                grad = grad[i]
            group["lr"] = (7.5e-6 if shared else 2.e-4) if adapting else .0015
            refs[name, i].grad = grad.clone() if learn else None
            if not learn:
                frozen[name, i] = [v.detach().clone() for v in values]
        adam.step()
        opt.step(w, adapting)
        for (name, i), p in refs.items():
            actual = [model.get_parameter(name), *opt.state[name]]
            if name in branches:
                actual = [v[i] for v in actual]
            if (name, i) in frozen:
                for a, b in zip(actual, frozen[name, i], strict=True):
                    assert torch.equal(a, b)
            value, m, v, clock = actual
            torch.testing.assert_close(value, p, rtol=1.e-5, atol=2.e-7)
            if p in adam.state:
                state = adam.state[p]
                assert clock.item() == state["step"].item()
                torch.testing.assert_close(m, state["exp_avg"], rtol=1.e-5, atol=1.e-10)
                torch.testing.assert_close(v, state["exp_avg_sq"], rtol=1.e-5, atol=1.e-12)
            else:
                assert not m.any() and not v.any() and clock.item() == 0
