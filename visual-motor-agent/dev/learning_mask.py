"""Task 00216. Assign the newest example and each replay example before either path learns."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch

import auto_mask as A
import cadence as C
import cadence_tape as T
import fixed_mask as F
from returns_plan import LENGTH


BLOCK = 2000
CYCLES = {"Warm": (16000, 20000, 24000), "Cold": (40000, 48000, 60000)}
SPECS = {f"{start}{rule}_s{seed}": (start, rule, seed)
         for start in CYCLES for seed in (1, 2) for rule in ("Auto", "Known")}
RUNS = tuple(SPECS)
ENERGY_RULES = tuple("ABCDEF")
ENERGY_SPECS = {f"{start}{rule}_s{seed}": (start, rule, seed)
                for start in CYCLES for rule in ENERGY_RULES for seed in (1, 2)}
LONG_SPECS = {f"Long{rule}_s{seed}": ("Long", rule, seed)
              for seed in (1, 2) for rule in ("C", "Known")}


def spec(run):
    if run in LONG_SPECS:
        return LONG_SPECS[run]
    return SPECS[run] if run in SPECS else ENERGY_SPECS[run]


def cycles(start):
    return (160000, 200000, 240000) if start == "Long" else CYCLES[start]


def checkpoints(start):
    return C.checkpoints(BLOCK, cycles(start))


def schedule(seed, steps):
    """No world-dependent replay boundaries. Starts index the global stream."""
    origins = T.draws(seed, steps)
    if np.any(origins > origins[:, :1]) or not np.array_equal(origins[:, 0], np.arange(len(origins))):
        raise ValueError("Noncausal replay")
    return origins


def labels(seed, origins):
    """Known control only. Each individual window ends in one of the two worlds."""
    return (((origins + T.WIDTH-1) // BLOCK + seed-1) % 2).astype(np.int8)


def interleave(sources, seed, steps):
    """Use each source in order, retaining the 31 mixed windows at each switch."""
    if steps % (2*BLOCK) or seed not in (1, 2):
        raise ValueError("Unbalanced stream")
    frames = np.empty((steps, 64, 64), dtype=np.uint8)
    for i, source in enumerate(sources):
        if source.shape != (steps//2, 64, 64) or source.dtype != np.uint8:
            raise ValueError("Unexpected source segment")
        frames.reshape(-1, 2, BLOCK, 64, 64)[:, i ^ (seed-1)] = source.reshape(-1, BLOCK, 64, 64)
    return frames


def stream(tapes, previous, start, seed):
    """Check that warm examples really follow vm-00199, with no frame rewind."""
    history = json.loads((previous / f"Routed_s{seed}" / "streams.json").read_text())
    steps = cycles(start)[-1]
    first = T.LENGTH if start == "Warm" else 0
    segments = []
    for d in T.DOMAINS:
        frames, _, _, _ = T.load(tapes, d, seed, length=LENGTH)
        if T.digest(frames[:T.LENGTH]) != history[d]["frames"] or history[d]["ticks"] != T.LENGTH:
            raise ValueError("vm-00196 recording does not extend vm-00199")
        segments.append(frames[first:first+steps//2])
    return interleave(segments, seed, steps)


class Trainer(F.RoutedTrainer):
    """The two optimizers own disjoint packed weights. One workspace runs both paths."""

    def __init__(self, model, mask, graph=True):
        super().__init__(model, mask, graph)
        self.selector = None
        self.calls = 0
        self.updates = {}
        self.seen = defaultdict(int)
        self.groups = {}

    @torch.no_grad()
    def compare(self):
        # Both activations must be recorded even if the previous tick ended on A.
        self.active = None
        history = self.batch
        past = history[:, :A.CONTEXT].contiguous()
        target = history[:, A.CONTEXT:].int()
        errors = []
        for i in (0, 1):
            self.activate(i)
            delta = self.model.dream(past, A.RECENT).int() - target
            errors.append(delta.square().sum((1, 2, 3), dtype=torch.int64))
        error = torch.stack(errors, dim=1)
        return (error[:, 1] < error[:, 0]).to(torch.int8), error

    def assign(self, batch):
        """Outputs refer to graph buffers. Consume or copy before the next call."""
        if batch.shape != self.batch.shape or batch.dtype != torch.uint8:
            raise ValueError("Expected eight complete observed windows")
        self.batch.copy_(batch)
        self.calls += 1
        if not self.graph or self.calls <= 5:
            return self.compare()
        if self.selector is None:
            self.selector = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.selector, stream=torch.cuda.current_stream()):
                self.decision = self.compare()
        self.selector.replay()
        self.active = 1
        return self.decision

    def learn(self, batch, choice):
        """One mean-loss step per nonempty group. A whole batch of 2s trains both."""
        if choice.shape != (T.BATCH,) or choice.dtype != np.int8:
            raise ValueError("One binary assignment per row required")
        key = choice.tobytes()
        if key not in self.groups:
            if np.all(choice == 2):
                rows = torch.arange(T.BATCH, device=batch.device)
                self.groups[key] = [(0, rows), (1, rows)]
            elif not np.isin(choice, (0, 1)).all():
                raise ValueError("Invalid assignment")
            else:
                self.groups[key] = [(i, torch.as_tensor(np.flatnonzero(choice == i), device=batch.device))
                                    for i in (0, 1) if np.any(choice == i)]
        for i, idx in self.groups[key]:
            self.activate(i)
            size = len(idx)
            group = self.batch[:size]
            group.copy_(batch.index_select(0, idx))
            half = self.halves[i]
            slot = i, size
            if not self.graph or self.seen[slot] < 5:
                C.update(self.model, [half], group)
                self.seen[slot] += 1
            else:
                if slot not in self.updates:
                    graph = self.updates[slot] = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                        C.update(self.model, [half], group)
                self.updates[slot].replay()
            half.clock += 1
            self.count += 1


def initialize(out, previous, start, seed):
    ref = previous / f"Routed_s{seed}"
    expected = json.loads((ref / "info.json").read_text())
    torch.manual_seed(seed)
    model = C.L.Model(C.MODEL).cuda()
    mask, sha = F.load_mask(out, model)
    tr = Trainer(model, mask)
    if (F.digest(tr.live) != expected["initial_sha256"] or expected["mask_sha256"] != sha
            or expected["seed"] != seed or expected["config"]["model"] != model.cfg):
        raise ValueError("Initialization mismatch")
    if start == "Warm":
        tr.restore(torch.load(ref / "training.pt", map_location="cuda", weights_only=True), sha)
    return tr


def life(out, previous, tapes, run, policy=None, resume=None):
    start, rule, seed = spec(run)
    if ((resume is not None) != (run in LONG_SPECS)
            or (policy is not None) != (run in ENERGY_SPECS)
            or (policy is not None and policy.rule != rule)):
        raise ValueError("Unexpected training policy")
    path = out / run
    path.mkdir(exist_ok=True)
    if any(path.iterdir()):
        raise FileExistsError("Use a fresh run directory")
    steps = cycles(start)[-1]
    frames = stream(tapes, previous, start, seed)
    origins = schedule(seed, steps)
    forced = labels(seed, origins) if rule == "Known" else None
    windows = torch.from_numpy(frames).cuda().unfold(0, T.WIDTH, 1).movedim(-1, 1)
    draws = torch.from_numpy(origins).cuda()
    tr = initialize(out, previous, start, seed)
    env = T.environments()
    info = dict(start=start, rule=rule, seed=seed, first=T.DOMAINS[seed-1], block=BLOCK,
                mask_sha256=F.MASK_HASH, views=list(T.DOMAINS), kind="latent",
                config=dict(env=env["discs"], court=env["court"], model=tr.model.cfg,
                            online=dict(steps=steps, batch=T.BATCH, watch=1)),
                stream_sha256=T.digest(frames), draws_sha256=T.digest(origins),
                device=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda)
    for d in T.DOMAINS:
        (path / d).mkdir()
    probe = torch.from_numpy(np.random.default_rng(214).integers(256, size=(1, 24, 64, 64), dtype=np.uint8)).cuda()
    ref = previous / f"Routed_s{seed}" / "boundaries.jsonl"
    old = json.loads(ref.read_text().splitlines()[-1 if start == "Warm" else 0])
    choices = np.empty(origins.shape, np.int8)
    actions = np.zeros(len(origins), np.uint8)
    errors = torch.empty((*origins.shape, 2), dtype=torch.int64, device="cuda")
    left = 0
    prior_time = 0.
    with (path / "boundaries.jsonl").open("x") as checks:
        if resume is not None:
            left, prev = resume.restore(tr, info, frames, origins, choices, errors, probe, path, checks)
            prior_time = prev["elapsed"]
        C.json_file(path / "info.json", info)
        begin = time.monotonic()

        def boundary(t):
            row = dict(step=t, updates=tr.count, halves=[tr.signature(i) for i in range(2)],
                       forecasts=tr.probe(probe), elapsed=prior_time + (time.monotonic()-begin))
            print(json.dumps(row), file=checks, flush=True)
            return row

        if resume is None:
            prev = boundary(0)
            for key in ("updates", "halves", "forecasts"):
                if prev[key] != old[key]:
                    raise ValueError(f"Initial vm-00199 state differs in {key}")
        for i in range(left, len(origins)):
            tick = i + T.WIDTH
            batch = windows.index_select(0, draws[i])
            chosen, error = tr.assign(batch)
            errors[i].copy_(error)
            if policy is None:
                choices[i] = chosen.cpu().numpy() if forced is None else forced[i]
            else:
                choices[i], actions[i] = policy.choose(error.cpu().numpy())
            tr.learn(batch, choices[i])
            if tick % BLOCK == 0:
                now = boundary(tick)
                decisions = choices[left:i+1]
                for k in (0, 1):
                    moves = int(((decisions == k) | (decisions == 2)).any(axis=1).sum())
                    before, after = prev["halves"][k], now["halves"][k]
                    if after["step"] != before["step"] + moves:
                        raise RuntimeError("Optimizer clock disagrees with assignments")
                    if not moves and (before != after or prev["forecasts"][k] != now["forecasts"][k]):
                        raise RuntimeError("Idle path changed")
                if policy is None or tick > steps - policy.withdraw:
                    np.testing.assert_array_equal(decisions, errors[left:i+1].argmin(-1).cpu().numpy()
                                                  if forced is None else forced[left:i+1])
                prev, left = now, i+1
                print(run, tick, f"{tick/now['elapsed']:.2f} tps", "clocks",
                      [h.clock for h in tr.halves], flush=True)
                if tick in checkpoints(start):
                    tr.write(path, tick, F.MASK_HASH)
    extra = {} if policy is None else {"action": actions}
    np.savez_compressed(path / "events.npz", starts=origins, choice=choices, error=errors.cpu().numpy(), **extra)
    C.save(path / "training.pt", tr.training(F.MASK_HASH))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "previous", "tapes"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--run", choices=RUNS, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        life(**vars(p.parse_args()))
