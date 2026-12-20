"""Task 00223. Route on recent local changes, optionally keeping a pair for three grids."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

import composite_train as T
from composite_experts import Experts


ARMS = ("Motion", "Persist")
RUNS = tuple(f"{a}_s{s}" for s in T.W.TRAIN_SEEDS for a in ARMS)
RADIUS, DECAY, HOLD = 10., .8, 3


def coordinates():
    """Absolute centers of the 4 x 4 pixel bins, indexed by tile, then bin."""
    y, x = torch.meshgrid(torch.arange(16), torch.arange(16), indexing="ij")
    xy = torch.stack((x, y), -1)*4 + 1.5
    return xy.view(4, 4, 4, 4, 2).transpose(1, 2).reshape(16, 16, 2)


def cues(observed, xy):
    if observed.shape[1:] != (24, 64, 64) or observed.dtype != torch.uint8:
        raise ValueError("Expected six four-frame grids of observed bytes")
    b = len(observed)
    down = F.avg_pool2d(observed.reshape(-1, 4, 64, 64).float(), 4)
    cells = down.view(b, 6, 4, 4, 4, 4, 4).permute(0, 1, 3, 5, 2, 4, 6)
    values = cells.reshape(b, 6, 16, 4, 16)
    # A static edge contributes nothing. Estimate change within each clip only.
    x = values - values.mean(3, keepdim=True)
    delta = x.diff(dim=3).abs()
    features = F.normalize(torch.cat((x, x.abs(), delta), dim=3).flatten(3), dim=-1)
    active = delta.amax((-1, -2)) > 2.
    mass = delta.sum(3)
    centers = (mass[..., None] * xy).sum(-2) / mass.sum(-1, keepdim=True).clamp_min(1.)
    return features * active[..., None], centers, active


def links(centers, active):
    """A changing tile reads the nearest previous change. Ties take the first tile."""
    offsets = centers[:, 1:, :, None] - centers[:, :-1, None, :]
    valid = active[:, 1:, :, None] & active[:, :-1, None, :]
    d2 = offsets.square().sum(-1).masked_fill(~valid, float("inf"))
    dist, parent = d2.min(-1)
    return parent, dist <= RADIUS**2


def gather(previous, parent):
    return previous.gather(1, parent[..., None].expand(-1, -1, previous.shape[-1]))


def evidence(features, parent, linked):
    """Causal evidence, at most six grids. No cross-window state in training."""
    history = [features[:, 0]]
    for t in range(1, 6):
        before = gather(history[-1], parent[:, t-1])
        history.append(features[:, t] + DECAY * linked[:, t-1, :, None] * before)
    return torch.stack(history, dim=1)


def allocate(fresh, parent, linked, persist, carry=None):
    """Reuse decisions for the four overlapping grids when appending predicted frames."""
    if carry is None:
        chosen = [fresh[:, 0]]
        age = [torch.zeros_like(fresh[:, 0, :, :1])]
    else:
        chosen = list(carry[0][:, 2:].unbind(1))
        age = list(carry[1][:, 2:].unbind(1))
    for t in range(len(chosen), 6):
        current = fresh[:, t]
        if persist:
            idx = parent[:, t-1]
            old_age = gather(age[-1], idx)
            keep = linked[:, t-1, :, None] & (old_age < HOLD-1)
            current = torch.where(keep, gather(chosen[-1], idx), current)
            age.append(torch.where(keep, old_age+1, 0))
        else:
            age.append(age[-1])
        chosen.append(current)
    return torch.stack(chosen, 1), torch.stack(age, 1)


class MotionExperts(Experts):
    def __init__(self, original, persist):
        super().__init__(original, "Fixed")
        self.persist = persist
        self.register_buffer("xy_bins", coordinates(), persistent=False)

    @torch.no_grad()
    def prepare(self, observed, carry=None):
        features, centers, active = cues(observed, self.xy_bins)
        parent, linked = links(centers, active)
        z = (evidence(features, parent, linked) @ self.projection).unflatten(-1, (32, 10))
        bits = torch.zeros_like(z).scatter_(-1, z.argmax(-1, keepdim=True), 1.)
        fresh = (bits.flatten(-2) @ self.votes).topk(2, dim=-1).indices
        ids, age = allocate(fresh, parent, linked, self.persist, carry)
        self.fixed = torch.cat((ids, ids[:, -1:], ids[:, -1:]), dim=1).flatten(1, 2)
        return ids, age


def build(arm, seed):
    if arm not in ARMS:
        raise ValueError("Unknown motion arm")
    model = T.build("Dense", seed)
    block = model.predictor.blocks[2]
    block.mlp = MotionExperts(block.mlp, arm == "Persist")
    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--seed", type=int, choices=(1, 2))
    p.add_argument("--parity", action="store_true")
    args = p.parse_args()
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.parity:
            import composite_parity
            composite_parity.gemm()
            for arm in ARMS:
                composite_parity.parity(arm, factory=build)
        else:
            if None in (args.out, args.arm, args.seed):
                p.error("Training requires --out, --arm and --seed")
            T.train(args.out, args.arm, args.seed, factory=build)
