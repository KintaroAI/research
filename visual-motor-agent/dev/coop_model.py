"""Task 00224. Joint competition among neighboring tiles with compatible motion."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

import motion_model as M


RUNS = tuple(f"Coop_s{s}" for s in M.T.W.TRAIN_SEEDS)


def motion(observed):
    """Direction from signed intensity changes and central spatial differences.

    Sum -It * (Ix, Iy) over three frame intervals within each grid. A constant
    edge cannot cast a vote. This estimates direction only, not optical flow.
    """
    frames = observed.float().reshape(-1, 4, 64, 64)
    change = frames[:, :-1] - frames[:, 1:]
    total = F.pad(frames[:, :-1] + frames[:, 1:], (1, 1, 1, 1), mode="replicate")
    dx = total[:, :, 1:-1, 2:] - total[:, :, 1:-1, :-2]
    dy = total[:, :, 2:, 1:-1] - total[:, :, :-2, 1:-1]
    stats = torch.stack((dx*change, dy*change, change.abs()), dim=1)
    per_tile = stats.reshape(len(observed), 6, 3, 3, 4, 16, 4, 16).sum((3, 5, 7))
    stats = per_tile.flatten(-2).transpose(-1, -2)
    return F.normalize(stats[..., :2], dim=-1), stats[..., 2]


def neighbors():
    ids = torch.arange(16)
    x, y = ids % 4, ids // 4
    return (x[:, None]-x).abs() + (y[:, None]-y).abs() == 1


def groups(centers, active, direction, adjacent, eye):
    """Transitive closure of a symmetric local graph on 16 tiles, including self."""
    distance = (centers.unsqueeze(-2) - centers.unsqueeze(-3)).square().sum(-1)
    cosine = direction @ direction.transpose(-1, -2)
    edge = adjacent & active.unsqueeze(-1) & active.unsqueeze(-2)
    edge = edge & (distance <= M.RADIUS**2) & (cosine >= .5)
    # Repeated squaring covers paths of lengths up to 2, 4, 8 and 16.
    reach = (edge | eye).float()
    for _ in range(4):
        reach = (reach @ reach).clamp_max_(1.)
    return reach.bool()


def components(observed):
    """Read-only diagnostic of spatial membership from the 24 input images."""
    device = observed.device
    _, centers, active = M.cues(observed, M.coordinates().to(device))
    direction, _ = motion(observed)
    return groups(centers, active, direction, neighbors().to(device),
                  torch.eye(16, device=device, dtype=torch.bool))


def shared_links(group, mass, parent, linked):
    """Choose one previous source and timer per group. Ties favor the first tile."""
    weights = mass[:, 1:].masked_fill(~linked, -1.)
    score, leader = weights.unsqueeze(-2).masked_fill(~group[:, 1:], -1.).max(-1)
    return parent.gather(-1, leader), score >= 0


class CoopExperts(M.MotionExperts):
    def __init__(self, original):
        super().__init__(original, True)
        self.register_buffer("adjacent", neighbors(), persistent=False)
        self.register_buffer("eye", torch.eye(16, dtype=torch.bool), persistent=False)

    @torch.no_grad()
    def prepare(self, observed, carry=None):
        features, centers, active = M.cues(observed, self.xy_bins)
        parent, linked = M.links(centers, active)
        z = (M.evidence(features, parent, linked) @ self.projection).unflatten(-1, (32, 10))
        bits = torch.zeros_like(z).scatter_(-1, z.argmax(-1, keepdim=True), 1.)
        scores = bits.flatten(-2) @ self.votes
        direction, mass = motion(observed)
        group = groups(centers, active, direction, self.adjacent, self.eye)
        fresh = (group.float() @ scores).topk(2, dim=-1).indices
        source, valid = shared_links(group, mass, parent, linked)
        ids, age = M.allocate(fresh, source, valid, True, carry)
        self.fixed = torch.cat((ids, ids[:, -1:], ids[:, -1:]), dim=1).flatten(1, 2)
        return ids, age


def build(arm, seed):
    if arm != "Coop":
        raise ValueError("Expected Coop")
    model = M.T.build("Dense", seed)
    block = model.predictor.blocks[2]
    block.mlp = CoopExperts(block.mlp)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, choices=M.T.W.TRAIN_SEEDS)
    parser.add_argument("--parity", action="store_true")
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.parity:
            import composite_parity
            composite_parity.gemm()
            composite_parity.parity("Coop", factory=build)
        else:
            if args.out is None or args.seed is None:
                parser.error("Training requires --out and --seed")
            M.T.train(args.out, "Coop", args.seed, factory=build)
