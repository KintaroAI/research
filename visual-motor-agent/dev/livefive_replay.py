"""Task 00387. Reconstruct the first 500 ticks with ordinary, independent AdamW optimizers."""
import copy

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters


N = 5
END = 500


def _array(value, shape, dtype, name):
    if value.shape != shape or value.dtype != dtype:
        raise ValueError(f"Invalid {name} layout")
    if dtype == np.float32 and not np.isfinite(value).all():
        raise ValueError(f"Nonfinite {name}")


def _snapshot(state, width):
    weights, moments, clocks = state
    _array(weights, (N, width), np.float32, "weights")
    _array(moments, (N, 2, width), np.float32, "moments")
    _array(clocks, (N,), np.int64, "clocks")
    if (moments[:, 1] < 0).any() or (clocks < 0).any() or (clocks >= 2**24).any():
        raise ValueError("Invalid AdamW state")


def _restore(net, weights, moments, clock):
    """Copy the source arrays even on CPU, and split the state at parameter boundaries."""
    model = copy.deepcopy(net).requires_grad_(True)
    model.zero_grad(set_to_none=True)
    device = next(model.parameters()).device
    vector_to_parameters(torch.tensor(weights, device=device), model.parameters())
    history = torch.tensor(moments, device=device)
    cuda = device.type == "cuda"
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.,
                                  fused=cuda, capturable=cuda)
    offset = 0
    for p in model.parameters():
        stop = offset + p.numel()
        a, b = history[:, offset:stop]
        optimizer.state[p] = dict(step=torch.tensor(float(clock), device=device, dtype=torch.float32),
                                  exp_avg=a.view_as(p), exp_avg_sq=b.view_as(p))
        offset = stop
    return model, optimizer


@torch.inference_mode()
def _issue(codec, learners, observed):
    """Forecast without any of the next eight frames, using the current parameters."""
    z = codec.codes(observed)
    forecasts = []
    for model, _ in learners:
        y = z[:, -1:] + model.ahead_block(z)
        forecasts.append((y.contiguous(), codec.paint(y).contiguous()))
    return forecasts


@torch.inference_mode()
def _score(codec, forecasts, actual):
    """Compare the original unrounded forecasts to the eight newly observed frames."""
    target, pixels = codec.codes(actual), actual.float()/255
    rows = []
    for y, rendered in forecasts:
        latent = (y-target).square().mean((1, 2, 3, 4))
        visual = (rendered-pixels).square().mean((1, 2, 3))
        rows.append(torch.stack((latent[0], visual[0])))
    return torch.stack(rows)


def _update(codec, learner, window):
    model, optimizer = learner
    z = codec.codes(window[:, :24])
    y = z[:, -1:] + model.ahead_block(z)
    target = window[:, 24:]
    code = F.mse_loss(y, codec.codes(target))
    image = F.mse_loss(codec.paint(y), target.float()/255.)
    (code+image).backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return torch.stack((code.detach(), image.detach()))


@torch.no_grad()
def _check_state(learners, reference):
    weights, moments, clocks = reference
    for j, (model, optimizer) in enumerate(learners):
        actual = parameters_to_vector(model.parameters()).cpu().numpy()
        np.testing.assert_array_equal(actual, weights[j], strict=True, err_msg=f"Model {j} weights")
        for k, key in enumerate(("exp_avg", "exp_avg_sq")):
            vector = parameters_to_vector(optimizer.state[p][key] for p in model.parameters())
            np.testing.assert_array_equal(vector.cpu().numpy(), moments[j, k], strict=True,
                                          err_msg=f"Model {j} {key}")
        steps = torch.stack([optimizer.state[p]["step"] for p in model.parameters()])
        np.testing.assert_array_equal(steps.cpu().numpy(), clocks[j], err_msg=f"Model {j} clocks")


@torch.inference_mode(False)
@torch.enable_grad()
def verify(codec, net, frames, initial, reference, trace, live, stride=16):
    """Replay logged writes and incumbent reads. The policy audit verifies the IDs separately."""
    if not isinstance(stride, int) or stride < 8 or len(frames) < END:
        raise ValueError("Invalid replay horizon or stride")
    _array(frames, (len(frames), 64, 64), np.uint8, "stream")
    n = (len(frames)-32)//stride + 1
    _array(trace["scores"], (n, N, 2), np.float32, "scores")
    active, writes = trace["active"], trace["writes"]
    _array(active, (n,), np.uint8, "incumbents")
    _array(writes, (len(frames)-31,), np.uint8, "writers")
    _array(trace["losses"], (len(frames)-31, 2), np.float32, "losses")
    _array(live, (n, 8, 64, 64), np.uint8, "live forecasts")
    if (active >= N).any() or (writes > N).any():
        raise ValueError("Unknown model")
    width = sum(p.numel() for p in net.parameters())
    _snapshot(initial, width)
    _snapshot(reference, width)
    learners = [_restore(net, *row) for row in zip(*initial, strict=True)]
    device = next(net.parameters()).device
    x = torch.tensor(frames[None, :END], device=device)
    losses = torch.zeros((END-31, 2), device=device, dtype=torch.float32)
    pending, scores, clips = {}, [], []
    count = 0
    for t in range(24, END+1):
        # The evidence for this tick must be computed before learning, even
        # though the parameters may already differ from those used at issue.
        if t in pending:
            scores.append(_score(codec, pending.pop(t), x[:, t-8:t]))
        if t >= 32:
            writer = int(writes[t-32])
            if writer != N:
                losses[t-32] = _update(codec, learners[writer], x[:, t-32:t])
                count += 1
        # Issue after the update, including at a simultaneous score and issue tick.
        if (t-24) % stride == 0 and t+8 <= len(frames):
            forecasts = _issue(codec, learners, x[:, t-24:t])
            pending[t+8] = forecasts
            slot = int(active[(t-24)//stride])
            clips.append((forecasts[slot][1][0]*255).round().clamp(0, 255).byte())
    # A clip issued by tick 500 can be due later. Check its pixels now but
    # exclude the subsequent targets from this prefix.
    due = len(range(32, END+1, stride))
    issued = min(n, len(range(24, END+1, stride)))
    np.testing.assert_array_equal(torch.stack(scores).cpu().numpy(), trace["scores"][:due],
                                  strict=True, err_msg="Prefix scores")
    np.testing.assert_array_equal(torch.stack(clips).cpu().numpy(), live[:issued],
                                  strict=True, err_msg="Live forecasts")
    np.testing.assert_array_equal(losses.cpu().numpy(), trace["losses"][:END-31],
                                  strict=True, err_msg="Update losses")
    _check_state(learners, reference)
    return count
