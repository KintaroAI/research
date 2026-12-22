"""Alternative initial states for the same protected readout."""
import torch
from torch.nn import functional as F

from loop_train import Trainer
from reserve_train import losses


ARMS = ("Zero", "Learned", "Retrieved")


def carry(net, z, length, start):
    """For already matched openings, differentiate through the remaining GRU steps.

    Clips are left-padded. The first valid clip only sets the routing decision.
    The supplied post-marker state is shared across the batch.
    """
    h = start.expand(len(z), -1, -1)
    first = z.shape[1]-length
    projection = net.input_gate(F.layer_norm(z, (64,)))
    for t, x in enumerate(projection.unbind(1)):
        r, u, n = x.chunk(3, -1)
        hr, hu, hn = net.state_gate(h).chunk(3, -1)
        candidate = torch.tanh(n + torch.sigmoid(r+hr)*hn)
        updated = torch.lerp(candidate, h, torch.sigmoid(u+hu+1))
        h = torch.where((t > first)[:, None, None], updated, h)
    return h


def from_start(net, batch, start):
    state = carry(net, batch["z"], batch["length"], start)
    trace = 1.5*F.layer_norm(state, (32,))
    clock = (batch["clock"][..., None] == net.ticks).flatten(1).float()
    timing = clock[:, None].expand(-1, 16, -1)*3.
    x = torch.cat([batch["p"], batch["z"][:, -1], timing, trace], -1)
    change = batch["h"].reshape(-1, 192) @ net.head + net.offset
    return dict(x=x, p=batch["p"], change=change.view_as(batch["p"]))


class Initial:
    """One state per new rule. Only Learned has parameters and Adam moments."""
    def __init__(self, arm, bank, device):
        if arm not in ARMS:
            raise ValueError(arm)
        self.learn = None
        self.fixed = torch.zeros(16, 32, device=device)
        if arm == "Retrieved":
            self.fixed = bank["states"][bank["selected"]].clone().to(device)
        elif arm == "Learned":
            self.learn = [torch.zeros_like(self.fixed, requires_grad=True),
                          torch.zeros_like(self.fixed), torch.zeros_like(self.fixed),
                          self.fixed.new_zeros(())]

    def value(self):
        return self.fixed if self.learn is None else self.learn[0].tanh()

    @torch.no_grad()
    def step(self):
        if self.learn is None:
            return
        raw, m, v, clock = self.learn
        m.lerp_(raw.grad, .1)
        v.lerp_(raw.grad.square(), .001)
        clock.add_(1)
        raw.sub_(.003 * (m/(1.-.9**clock)) / ((v/(1.-.999**clock)).sqrt()+1.e-8))


class BranchTrainer(Trainer):
    def __init__(self, net, codec, branch, opt, initial, example):
        super().__init__(codec, branch, opt, True, example)
        self.net, self.initial = net, initial

    def update(self):
        self.model.zero_grad(set_to_none=True)
        if self.initial.learn is not None:
            self.initial.learn[0].grad = None
        inputs = from_start(self.net, self.batch, self.initial.value())
        errors = losses(self.codec, self.model(inputs), self.batch)
        errors.sum().backward()
        self.opt.step(self.model.one, adapting=True)
        self.initial.step()
        return errors.detach()
