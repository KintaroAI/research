"""Task 00281. A per-location memory and four branches on frozen forecasts."""
import math

import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("Delay", "Memory", "Budget", "Fatigue")
TIMES = (0, 500, 3000, 6000, 12000, 24000)
N = 4
BRANCHES = ("up", "bias", "down")


def active(weights):
    return (weights > 0).any((0, 1))


def leaders(weights):
    return weights.mean(1).argmax(1)


class Loop(nn.Module):
    def __init__(self, arm, device):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.sparse = arm in ("Budget", "Fatigue")
        width = 128 + 64 + 50 + (320 if arm == "Delay" else 32)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(281)
            self.sense = nn.Linear(96, N)
            self.up = nn.Parameter(torch.randn(N, width, 64)/math.sqrt(width))
            self.bias = nn.Parameter(torch.zeros(N, 1, 64))
            self.down = nn.Parameter(torch.zeros(N, 64, 128))
            if arm != "Delay":
                self.input_gate = nn.Linear(64, 96)
                self.state_gate = nn.Linear(32, 96, bias=False)
        self.head = nn.Parameter(torch.zeros(192, 64))
        self.offset = nn.Parameter(torch.zeros(64))
        self.register_buffer("ticks", torch.arange(25))
        self.register_buffer("ids", torch.arange(N))
        self.register_buffer("decay", torch.tensor([.8**i for i in range(4,-1,-1)]).view(1,5,1,1))
        self.to(device)

    def compete(self, logits):
        if self.sparse:
            # Select two branches per example, then mix locally at each patch.
            ids = logits.mean(1).topk(2).indices
            mask = (ids[..., None] == self.ids).any(1)
            logits = logits.masked_fill(~mask[:, None], -1.e4)
        return logits.softmax(-1)

    def remember(self, z, length, off):
        """A GRU with a +1 retention bias. No state crosses episode boundaries."""
        state = z.new_zeros(len(z), 16, 32)
        usage = z.new_zeros(len(z), 1, N)
        fatigue = self.arm == "Fatigue" and not off
        projected = self.input_gate(F.layer_norm(z, (64,)))
        for i, x in enumerate(projected.unbind(1)):
            valid = (length >= z.shape[1]-i)[:, None, None]
            r, u, n = x.chunk(3, -1)
            hr, hu, hn = self.state_gate(state).chunk(3, -1)
            candidate = torch.tanh(n + torch.sigmoid(r+hr)*hn)
            state = torch.where(valid, torch.lerp(candidate, state, torch.sigmoid(u+hu+1)), state)
            if fatigue and i < z.shape[1]-1:
                with torch.no_grad():
                    votes = self.vote(z[:, i], state, usage)
                    usage = torch.where(valid, .65*usage+.35*votes.mean(1, keepdim=True), usage)
        return state, usage

    def vote(self, z, state, usage):
        return self.compete(self.sense(torch.cat([z, state], -1)).tanh() - 4.*usage)

    def forward(self, data, fixed=None, short=False, swap=False, off=False):
        z = data["z"]
        if self.arm == "Delay":
            last = z[:, -6:]
            trace = ((last[:, 1:]-last[:, :-1])*self.decay).transpose(1, 2).flatten(2)
            weights = self.vote(last[:, -1], z.new_zeros(len(z), 16, 32), 0.)
        else:
            length = data["length"].clamp(max=6) if short else data["length"]
            state, usage = self.remember(z, length, off)
            weights = self.vote(z[:, -1], state, usage)
            if swap:
                # Adjacent paired orders. Intervene on the readout state alone.
                state = state.reshape(-1, 2, 16, 32).flip(1).reshape_as(state)
            trace = 1.5*F.layer_norm(state, (32,))
        if fixed is not None:
            weights = fixed
        clock = (data["clock"][..., None] == self.ticks).flatten(1).float()
        timing = clock[:, None].expand(-1, 16, -1)*3.
        x = torch.cat([data["p"], z[:, -1], timing, trace], -1)
        if self.sparse:
            ids = weights.mean(1).topk(2).indices
            # Gather the two selected networks. The other two do no readout work.
            hidden = F.silu((x[:, None] @ self.up[ids])+self.bias[ids])
            branch = hidden @ self.down[ids]
            gains = weights.gather(2, ids[:, None].expand(-1, 16, -1)).transpose(1, 2)
            mix = (branch*gains[..., None]).sum(1)
        else:
            hidden = F.silu(x.flatten(0, 1) @ self.up+self.bias)
            branch = torch.bmm(hidden, self.down)
            mix = (branch*weights.reshape(-1, N).T[..., None]).sum(0).view(-1, 16, 128)
        change = data["h"].reshape(-1, 192) @ self.head + self.offset
        return data["p"]+mix+change.view_as(mix), weights


class Adam:
    """Per-branch Adam with exact no-op on idle weights, moments and clocks."""

    def __init__(self, model):
        self.model = model
        self.state = {}
        for name, param in model.named_parameters():
            n = N if name in BRANCHES else 1
            self.state[name] = [torch.zeros_like(param), torch.zeros_like(param),
                                param.new_zeros(n, *([1]*(param.ndim-1)))]

    @torch.no_grad()
    def step(self, weights, adapting):
        mask = active(weights) if self.model.sparse else None
        for name, param in self.model.named_parameters():
            branch = name in BRANCHES
            shared = name in ("head", "offset")
            if shared and not adapting:
                continue
            if param.grad is None:
                raise ValueError("Missing gradient")
            rate = 7.5e-6 if shared else (2.e-4 if adapting else 1.5e-3)
            m, v, step = self.state[name]
            if branch and mask is not None:
                chosen = mask.view_as(step)
                m.copy_(torch.where(chosen, torch.lerp(m, param.grad, .1), m))
                v.copy_(torch.where(chosen, torch.lerp(v, param.grad.square(), .001), v))
                step.add_(chosen)
            else:
                chosen = None
                m.lerp_(param.grad, .1)
                v.lerp_(param.grad.square(), .001)
                step.add_(1)
            age = step.clamp_min(1)
            update = (m/(1.-.9**age))/((v/(1.-.999**age)).sqrt()+1.e-8)
            candidate = param-rate*update
            param.copy_(candidate if chosen is None else torch.where(chosen, candidate, param))
