"""Four small corrections to one shared Transformer's next-code readout."""
import math

import torch
from torch import nn
from torch.nn import functional as F


ARMS = ("Plain", "Clock", "Trace", "Routed", "Primed", "Random")
POLICIES = ("Uniform", "UniformMasked", "Gated", "GatedMasked")
TIMES = (0, 500, 3000, 6000, 12000, 24000)
N, HIDDEN = 4, 64
WIDTH = 128 + 64 + 50 + 64 + 5*64


def coefficients(device):
    return torch.tensor([.8**i for i in (4, 3, 2, 1, 0)], device=device)


def gate(logits):
    """Reserve ten percent for all branches. Compete locally for the rest."""
    winners = logits.detach().topk(2, dim=-1).indices
    selected = (torch.arange(N, device=logits.device) == winners[..., None]).any(-2)
    return .9*logits.masked_fill(~selected, -1.e4).softmax(-1) + .1*logits.softmax(-1)


def choose(weights):
    """The two largest mean contributions own the update for this window."""
    ids = weights.mean((0, 1)).topk(2).indices
    return (ids[:, None] == torch.arange(N, device=ids.device)).any(0)


class Branches(nn.Module):
    def __init__(self, device):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(280)
            self.up = nn.Parameter(torch.randn(N, WIDTH, HIDDEN)/math.sqrt(WIDTH))
            self.bias = nn.Parameter(torch.zeros(N, 1, HIDDEN))
            self.down = nn.Parameter(torch.zeros(N, HIDDEN, 128))
            self.sense = nn.Linear(128, N)
            self.successor = nn.Parameter(torch.eye(N))
        # Zero-initialized change to the final shared affine projection only.
        self.head = nn.Parameter(torch.zeros(192, 64))
        self.offset = nn.Parameter(torch.zeros(64))
        self.register_buffer("decay", coefficients("cpu").view(1, 5, 1, 1))
        self.register_buffer("ticks", torch.arange(25))
        self.to(device)

    def inputs(self, data, arm):
        z = data["z"]
        clock = (data["clock"][..., None] == self.ticks).flatten(1).float()
        timing = clock[:, None].expand(-1, 16, -1) * (arm != "Plain") * 3.
        ordered = float(arm not in ("Plain", "Clock"))
        # Causal delay line with decaying signed transitions. Holds add no delta.
        trace = ((z[:, 1:]-z[:, :-1])*self.decay).transpose(1, 2).flatten(2)
        return torch.cat([data["p"], z[:, -1], timing,
                          ordered*data["route"], ordered*trace], -1)

    def votes(self, z, primed, intervention=None):
        # The previous five clips alone set readiness. The sixth supplies
        # evidence and surprise. No future slot enters this gate.
        delta = torch.cat((torch.zeros_like(z[:, :1]), z[:, 1:]-z[:, :-1]), dim=1)
        evidence = self.sense(torch.cat([z, delta], -1))
        activation = evidence[:, :5].softmax(-1)
        messages = (activation-.25) @ self.successor
        weighted = self.decay*messages
        if intervention is not None:
            donor, fresh = intervention
            # Replace only the earlier trace. New evidence progressively
            # replaces the donor. All direct student features stay fixed.
            prefix = 5-fresh
            weighted = torch.cat((weighted[donor, :prefix], weighted[:, prefix:]), dim=1)
        prior = 2.*torch.tanh(weighted.sum(1))
        trust = torch.exp(-3.*(z[:, -1]-z[:, -2]).square().mean(-1, keepdim=True))
        return gate(evidence[:, -1] + float(primed)*trust*prior)

    def forward(self, data, arm, policy=None, fixed=None, intervention=None, erase=False):
        trace = arm == "Primed" and not erase
        weights = self.votes(data["z"], trace, intervention) if fixed is None else fixed
        uniform = arm in ("Plain", "Clock", "Trace") or (policy or "").startswith("Uniform")
        gains = torch.full_like(weights, .25) if uniform else weights
        x = self.inputs(data, arm).reshape(1, -1, WIDTH).expand(N, -1, -1)
        corrections = torch.bmm(F.silu(torch.bmm(x, self.up)+self.bias), self.down)
        mix = (corrections * gains.reshape(-1, N).T[..., None]).sum(0).view(-1,16,128)
        change = data["h"].view(-1, 192) @ self.head + self.offset
        return data["p"]+mix+change.view_as(mix), weights, gains


class Adam:
    """Per-branch Adam with exact no-op on idle weights, moments and clocks."""

    def __init__(self, model):
        self.model = model
        self.state = {}
        for name, param in model.named_parameters():
            n = N if name in ("up", "bias", "down") else 1
            self.state[name] = [torch.zeros_like(param), torch.zeros_like(param),
                                param.new_zeros(n, *([1]*(param.ndim-1)))]

    @torch.no_grad()
    def step(self, arm, weights, policy):
        adapting = policy is not None
        mask = choose(weights) if (policy or "").endswith("Masked") else None
        for name, param in self.model.named_parameters():
            branch = name in ("up", "bias", "down")
            shared = name in ("head", "offset")
            if shared and not adapting:
                continue
            if not (branch or shared) and (arm not in ("Routed", "Primed")
                                          or (policy or "").startswith("Uniform")):
                continue
            if param.grad is None:
                raise ValueError("Missing gradient")
            rate = 7.5e-6 if shared else (3.e-5 if adapting else 1.e-3)
            m, v, step = self.state[name]
            if branch and mask is not None:
                active = mask.view_as(step)
                m.copy_(torch.where(active, torch.lerp(m, param.grad, .1), m))
                v.copy_(torch.where(active, torch.lerp(v, param.grad.square(), .001), v))
                step.add_(active)
            else:
                active = None
                m.lerp_(param.grad, .1)
                v.lerp_(param.grad.square(), .001)
                step.add_(1)
            age = step.clamp_min(1)
            update = (m/(1.-.9**age))/((v/(1.-.999**age)).sqrt()+1.e-8)
            candidate = param-rate*update
            param.copy_(candidate if active is None else torch.where(active, candidate, param))
