"""One saved post-marker state for the protected readout of task 00283."""
import torch
from torch.nn import functional as F

import loop_data
from priming_cache import spatial
from reserve_model import features, matches


@torch.no_grad()
def familiar_state(net, codec):
    """Only the initial four frames of the first R training history enter vision."""
    marker = next(loop_data.train("R"))[:1, :4].copy()
    x = torch.from_numpy(marker).to(net.ticks.device)
    z = spatial(codec.codes(x))
    if z.shape != (1, 1, 16, 64):
        raise ValueError("Expected a single encoded opening clip")
    h, _ = net.remember(z, z.new_ones(1, dtype=torch.long), off=True)
    return h[0].clone()


def opening(key, z, length):
    """Detect with the same visual key, consulting only the first valid clip."""
    start = z.shape[1]-length
    first = z[torch.arange(len(z), device=z.device), start]
    return matches(key, first[:, None], torch.ones_like(length))


@torch.no_grad()
def states(net, z, length, key, donor):
    """Return the state after two cues and the final state of the frozen Budget GRU.

    Reproduce Loop.remember with one intervention after the opening update.
    The selector remains external. Future clips cannot affect that decision.
    """
    if net.arm != "Budget" or donor.shape != (16, 32):
        raise ValueError("Expected vm-00266 Budget and one fixed spatial state")
    use = opening(key, z, length)
    start = z.shape[1]-length
    state = z.new_zeros(len(z), 16, 32)
    cue = torch.zeros_like(state)
    projected = net.input_gate(F.layer_norm(z, (64,)))
    for i, x in enumerate(projected.unbind(1)):
        r, u, n = x.chunk(3, -1)
        hr, hu, hn = net.state_gate(state).chunk(3, -1)
        candidate = torch.tanh(n + torch.sigmoid(r+hr)*hn)
        update = torch.lerp(candidate, state, torch.sigmoid(u+hu+1))
        state = torch.where((i >= start)[:, None, None], update, state)
        state = torch.where((use & (i == start))[:, None, None], donor, state)
        cue = torch.where((i == start+2)[:, None, None], state, cue)
    return cue, state


@torch.no_grad()
def reset_features(net, batch, key, donor):
    """Hold the original forecast, latest code, timing and shared head fixed."""
    data = features(net, batch)
    _, state = states(net, batch["z"], batch["length"], key, donor)
    data["x"][..., -32:] = 1.5*F.layer_norm(state, (32,))
    return data
