"""Task 00285. Learn opening keys from consecutive failed default predictions."""
import torch
from torch.nn import functional as F

from priming_cache import grid
from reserve_model import recruit
from start_model import BranchTrainer, Initial, from_start


ARMS = ("Learned", "Retrieved")
TIMES = (0, 500, 3000, 6000, 12000, 24000, 36000, 48000, 63000)


def distance(key, first):
    d = (first-key["code"].to(first.device)).square().mean((-1, -2))
    return d.masked_fill(d >= key["threshold"]**2, torch.inf)


def routes_for(keys, z, length, t):
    first = z[torch.arange(len(z), device=z.device), z.shape[1]-length]
    best = z.new_full((len(z),), torch.inf)
    route = torch.full_like(length, -1, dtype=torch.int8)
    for key in keys:
        if key["at"] <= t:
            d = distance(key, first)
            route[d < best] = key["slot"]
            best = torch.minimum(d, best)
    return route


@torch.no_grad()
def scan(z, length, loss, baseline, idle):
    """Route before the outcome. Credit the four misses only after a trigger.

    Frozen errors cannot be changed by training a spare. Vectorize each
    new key's independent matches on later windows, never on its own prefix.
    """
    if not torch.isfinite(loss).all() or baseline <= 0:
        raise ValueError("Invalid error stream")
    first = z[torch.arange(len(z)), z.shape[1]-length]
    route = torch.full_like(length, -1, dtype=torch.int8)
    event, learnslot = route.clone(), route.clone()
    best = z.new_full((len(z),), torch.inf)
    keys, misses = [], 0
    for i in range(len(loss)):
        if route[i] >= 0:
            learnslot[i] = route[i]
            misses = 0
            continue
        misses += 1
        if misses < 4 or len(keys) == len(idle):
            continue
        stop = i+1
        recent = slice(stop-4, stop)
        error = float(loss[recent].mean())
        if error <= 4*baseline:
            continue
        key = recruit(z[recent], length[recent], error, baseline)
        if not key["enabled"] or any(key["positions"]):
            continue
        slot = idle[len(keys)]
        key.update(at=stop, slot=slot)
        keys.append(key)
        event[i] = slot
        learnslot[recent] = slot
        misses = 0
        d = distance(key, first[stop:])
        route[stop:][d < best[stop:]] = slot
        best[stop:] = torch.minimum(d, best[stop:])
    return dict(keys=keys, route=route, event=event, learnslot=learnslot,
                baseline=baseline, idle=idle)


def new_state(seed, device):
    """Both arms update the same bounded state, starting with fresh moments."""
    initial = Initial("Learned", None, device)
    if seed is not None:
        with torch.no_grad():
            raw = torch.atanh(seed.clamp(-1+1.e-6, 1-1.e-6))
            initial.learn[0].copy_(raw)
    return initial


def frame(video):
    return (255*video[:, 6]).round().clamp(0, 255).byte()


class LiveTrainer(BranchTrainer):
    def predict(self, batch):
        inputs = from_start(self.net, batch, self.initial.value())
        y = self.model(inputs)
        return y, self.codec.paint(grid(y))

    def update(self):
        self.model.zero_grad(set_to_none=True)
        self.initial.learn[0].grad = None
        y, video = self.predict(self.batch)
        live = frame(video.detach())
        errors = torch.stack((F.mse_loss(y, self.batch["target"]),
                              F.mse_loss(video, self.batch["pixels"].float()/255.)))
        errors.sum().backward()
        self.opt.step(self.model.one, adapting=True)
        self.initial.step()
        return errors.detach(), live
