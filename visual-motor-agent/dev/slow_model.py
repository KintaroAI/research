"""Task 00228. Track a passive FP64 average after each single-window correction step."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

import latest_model as L


HALF = 7000
ALPHA = L.C.rate(HALF)


def sample_indices(bank):
    """First, middle and last scalar of every named parameter in vector order."""
    indices, offset = [], 0
    for p in bank.parameters():
        indices.extend((offset, offset + p.numel()//2, offset + p.numel()-1))
        offset += p.numel()
    return indices


class Slow:
    def __init__(self, folder, seed):
        self.folder, self.seed = folder, seed
        self.count = 0

    @torch.no_grad()
    def start(self, bank, digest, steps=L.UPDATES):
        self.folder.mkdir(parents=True, exist_ok=False)
        self.bank, self.digest = bank, digest
        self.value = parameters_to_vector(bank.parameters()).double()
        self.indices = torch.tensor(sample_indices(bank), device=self.value.device)
        self.trace = self.value.new_empty((steps, len(self.indices)), dtype=torch.float32)

    @torch.no_grad()
    def advance(self):
        # This runs once after the optimizer, including during CUDA graph replay.
        live = parameters_to_vector(self.bank.parameters())
        self.value.lerp_(live.double(), ALPHA)
        torch.index_select(live, 0, self.indices, out=self.trace[self.count])
        self.count += 1

    def state(self):
        flat = self.value.float()
        state, offset = {}, 0
        for name, p in self.bank.named_parameters():
            state[name] = flat[offset:offset+p.numel()].view_as(p)
            offset += p.numel()
        return state

    def save(self, tick, updates):
        if self.count != updates or updates != tick//L.W.EPISODE*L.VALID:
            raise ValueError("Slow update counter diverged")
        L.C.save(self.folder / f"{tick}.pt",
                 dict(arm="Slow", seed=self.seed, tick=tick, updates=updates, half=HALF,
                      base_sha256=self.digest, state=self.state()))

    def finish(self):
        if self.count != L.UPDATES:
            raise ValueError("Incomplete moving average")
        np.save(self.folder / "trace.npy", self.trace.cpu().numpy())
        L.C.json_file(self.folder / "info.json",
                      dict(seed=self.seed, half=HALF, updates=self.count, base_sha256=self.digest,
                           alpha=ALPHA, indices=self.indices.tolist()))


def same_live(out, latest, seed):
    """Require exact live weights and the same training stream before reusing forecasts."""
    run = f"Latest_s{seed}"
    here, old = out / run, latest / run
    for name in ("starts.npy", "info.json"):
        if (here / name).read_bytes() != (old / name).read_bytes():
            raise ValueError(f"Live training metadata changed at {name}")
    for tick in L.STEPS:
        records = [torch.load(p / f"{tick}.pt", map_location="cpu", weights_only=True) for p in (here, old)]
        weights = [r.pop("state") for r in records]
        if records[0] != records[1]:
            raise ValueError(f"Live checkpoint metadata changed at {tick}")
        torch.testing.assert_close(*weights, rtol=0, atol=0)
    states = [torch.load(p / "optimizers.pt", map_location="cpu", weights_only=True) for p in (here, old)]
    if states[0][0]["param_groups"] != states[1][0]["param_groups"]:
        raise ValueError("Optimizer configuration changed")
    torch.testing.assert_close(states[0][0]["state"], states[1][0]["state"], rtol=0, atol=0)
    print(run, "all live checkpoints, inputs and optimizer matched vm-00212", flush=True)


def parity(out, previous, seed):
    """Compare single-step EMA against a separate eager per-tensor update."""
    base, digest = L.M.frozen(previous, seed, "cuda")
    bank = L.M.build(seed).cuda()
    observer = Slow(out / f"parity_s{seed}", seed)
    observer.start(bank, digest, steps=11)
    trainer = L.LatestTrainer(base, bank)
    reference = {k: p.detach().double() for k, p in bank.named_parameters()}
    for _ in range(11):
        batch = torch.randint(256, (1, 32, 64, 64), device="cuda", dtype=torch.uint8)
        trainer.step(batch)
        live = parameters_to_vector(bank.parameters()).detach()
        observer.advance()
        torch.testing.assert_close(live, parameters_to_vector(bank.parameters()), atol=0, rtol=0)
        for k, p in bank.named_parameters():
            reference[k] = reference[k]*(1.-ALPHA) + p.detach().double()*ALPHA
        expected = torch.cat([p.flatten() for p in reference.values()])
        torch.testing.assert_close(observer.value, expected, atol=1.e-14, rtol=1.e-13)
        torch.testing.assert_close(observer.trace[observer.count-1], live[observer.indices], atol=0, rtol=0)
    torch.testing.assert_close(observer.state(), {k: v.float() for k, v in reference.items()}, atol=0, rtol=0)
    observer.folder.rmdir()
    print("Passive average matches 11 independent post-step updates, live weights unchanged")


if __name__ == "__main__":
    import tempfile
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--previous", type=Path, required=True)
    p.add_argument("--replay", type=Path)
    p.add_argument("--latest", type=Path)
    p.add_argument("--seed", type=int, choices=L.W.TRAIN_SEEDS, required=True)
    p.add_argument("--parity", action="store_true")
    args = p.parse_args()
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.parity:
            L.parity(args.previous, args.seed)
            with tempfile.TemporaryDirectory() as tmp:
                parity(Path(tmp), args.previous, args.seed)
        else:
            if None in (args.out, args.replay, args.latest):
                p.error("Training requires --out, --replay and --latest")
            slow = Slow(args.out / f"Slow_s{args.seed}", args.seed)
            L.train(args.out, args.previous, args.replay, args.seed, observer=slow)
            slow.finish()
            same_live(args.out, args.latest, args.seed)
