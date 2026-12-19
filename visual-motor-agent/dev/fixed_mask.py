"""Tasks 00211, 00213 and 00214. Fixed, complementary AdamW sets with dense or routed prediction."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

import cadence as C
import cadence_tape as T


TOTAL, MASK_SEED, BLOCK = 4_113_348, 211, C.BLOCKS["Short"]
ARMS = ("Split", "Alternating", "Routed")
MASK_HASH = "e76d6996df50804553f1cede2d3afb16e850b4b9f4a191a2a0dcf196e0553657"


def partition(size):
    if size % 2:
        raise ValueError("An exact split needs an even number of parameters")
    mask = np.zeros(size, dtype=bool)
    mask[np.random.default_rng(MASK_SEED).permutation(size)[:size//2]] = True
    return mask


def metadata(model, bits):
    names, params = zip(*model.named_parameters())
    size = sum(p.numel() for p in params)
    if size != TOTAL or not all(p.requires_grad for p in params):
        raise ValueError("Expected the full Eight model")
    return dict(seed=MASK_SEED, bitorder="little", names=list(names), shapes=[list(p.shape) for p in params],
                total=size, half=size//2, sha256=T.digest(bits))


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    bits = np.packbits(partition(TOTAL), bitorder="little")
    meta = metadata(C.L.Model(C.MODEL), bits)
    with (out / "mask.bin").open("xb") as f:
        f.write(bits.tobytes())
    with (out / "mask.json").open("x") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
    print(f"{meta['half']} coordinates per half, SHA-256 {meta['sha256']}")


def load_mask(out, model):
    bits = np.fromfile(out / "mask.bin", dtype=np.uint8)
    meta = metadata(model, bits)
    if (json.loads((out / "mask.json").read_text()) != meta or
            len(bits) != (TOTAL+7)//8 or meta["sha256"] != MASK_HASH):
        raise ValueError("Partition or parameter layout mismatch")
    return np.unpackbits(bits, count=TOTAL, bitorder="little").astype(bool), meta["sha256"]


def select(arm, world, count):
    """World and count before the current valid optimizer update, both zero-based."""
    if arm not in ARMS or world not in (0, 1):
        raise ValueError("Invalid arm or world")
    return count % 2 if arm == "Alternating" else world


def digest(tensor):
    return T.digest(tensor.detach().cpu().numpy())


class Half:
    """A packed parameter, moments and clock for a single fixed set of coordinates."""
    def __init__(self, model, live, active, graph):
        self.model, self.live = model, live
        self.index = torch.as_tensor(np.flatnonzero(active), device=live.device)
        self.weight = torch.nn.Parameter(live.index_select(0, self.index))
        self.opt = torch.optim.AdamW([self.weight], lr=model.cfg["lr"], weight_decay=0.,
                                     capturable=graph, fused=graph)
        self.clock = 0

    @torch.no_grad()
    def step(self):
        # cadence.update assigns every gradient afresh before calling this method.
        grads = torch.cat([p.grad.reshape(-1) for p in self.model.parameters()])
        self.weight.grad = grads.index_select(0, self.index)
        self.opt.step()
        self.live.index_copy_(0, self.index, self.weight)

    @torch.no_grad()
    def signature(self, visible=True):
        state = self.opt.state.get(self.weight, {})
        if self.clock != (int(state["step"].item()) if state else 0):
            raise RuntimeError("Optimizer clock mismatch")
        actual = self.live.index_select(0, self.index).view(torch.int32)
        expected = self.weight.view(torch.int32) if visible else torch.zeros_like(actual)
        if not torch.equal(actual, expected):
            raise RuntimeError("Packed weights disagree with the effective model")
        return dict(step=self.clock, weight=digest(self.weight),
                    exp_avg=digest(state["exp_avg"]) if state else None,
                    exp_avg_sq=digest(state["exp_avg_sq"]) if state else None)


class Trainer:
    routed = False

    def __init__(self, model, mask, graph=True):
        self.model = model
        self.live = parameters_to_vector(model.parameters()).detach()
        if mask.dtype != bool or mask.shape != (self.live.numel(),):
            raise ValueError("Expected one Boolean per scalar")
        vector_to_parameters(self.live, model.parameters())
        self.halves = [Half(model, self.live, active, graph) for active in (mask, ~mask)]
        self.batch = self.live.new_empty((T.BATCH, T.WIDTH, 64, 64), dtype=torch.uint8)
        self.graph = graph
        self.captures = [None, None]
        self.outputs = [None, None]
        self.warm = [0, 0]
        self.count = 0

    def signature(self, which):
        return self.halves[which].signature()

    def step(self, batch, which):
        half = self.halves[which]
        self.batch.copy_(batch)
        if not self.graph or self.warm[which] < 5:
            losses = C.update(self.model, [half], self.batch)
            self.warm[which] += 1
        else:
            # Graphs share the same dense model and input. Each writes to one optimizer only.
            if self.captures[which] is None:
                self.captures[which] = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.captures[which], stream=torch.cuda.current_stream()):
                    self.outputs[which] = C.update(self.model, [half], self.batch)
            self.captures[which].replay()
            losses = self.outputs[which]
        half.clock += 1
        self.count += 1
        return losses

    def training(self, sha):
        return dict(state=self.model.state_dict(), optimizers=[h.opt.state_dict() for h in self.halves],
                    updates=self.count, mask_sha256=sha)

    def restore(self, data, sha):
        if bool(data.get("routed")) != self.routed:
            raise ValueError("Mismatched forward path")
        if self.count or data["mask_sha256"] != sha:
            raise ValueError("Reload into a fresh trainer with the matching mask")
        self.model.load_state_dict(data["state"])
        for h, state in zip(self.halves, data["optimizers"], strict=True):
            h.weight.detach().copy_(self.live.index_select(0, h.index))
            h.opt.load_state_dict(state)
            h.clock = int(h.opt.state[h.weight]["step"].item()) if h.opt.state.get(h.weight) else 0
        self.count = sum(h.clock for h in self.halves)
        if self.count != data["updates"]:
            raise ValueError("Inconsistent checkpoint clocks")


class RoutedTrainer(Trainer):
    """The packed halves own the weights. One fixed buffer feeds every model operation."""
    routed = True

    def __init__(self, model, mask, graph=True):
        super().__init__(model, mask, graph)
        # Both halves are present solely for the initial checksum and state restoration.
        self.active = None

    @torch.no_grad()
    def activate(self, which):
        if which not in (0, 1):
            raise ValueError("Choose the world before using the network")
        if which != self.active:
            half = self.halves[which]
            self.live.zero_()
            self.live.index_copy_(0, half.index, half.weight)
            self.active = which

    def step(self, batch, which):
        self.activate(which)
        return super().step(batch, which)

    def signature(self, which):
        return self.halves[which].signature(self.active in (None, which))

    @torch.no_grad()
    def probe(self, batch):
        results = []
        for i in range(2):
            self.activate(i)
            results.append(digest(self.model.dream(batch, 16)))
        return results

    def write(self, run, tick, sha):
        # Forecasts load the evaluated world's view, independently of the last training block.
        for i, domain in enumerate(T.DOMAINS):
            self.activate(i)
            C.save(run / domain / f"ckpt_{tick:08d}.pt",
                   dict(cfg=self.model.cfg, state=self.model.state_dict(), domain=domain, mask_sha256=sha))

    @torch.no_grad()
    def training(self, sha):
        # Save both sets for resumption, never a half-zeroed scratch buffer.
        data = super().training(sha)
        both = torch.empty_like(self.live)
        for h in self.halves:
            both.index_copy_(0, h.index, h.weight)
        offset = 0
        for name, p in self.model.named_parameters():
            data["state"][name] = both[offset:offset+p.numel()].view_as(p)
            offset += p.numel()
        data["routed"] = True
        return data

    def restore(self, data, sha):
        super().restore(data, sha)
        self.active = None


def life(out, ordinary, arm, seed):
    run = out / f"{arm}_s{seed}"
    run.mkdir(exist_ok=True)
    if any(run.iterdir()):
        raise FileExistsError("Use an empty run folder")
    reference = ordinary / f"Short_s{seed}"
    expected = json.loads((reference / "info.json").read_text())
    schedule = np.load(reference / "events.npy", allow_pickle=False)[:, :2]
    torch.manual_seed(seed)
    model = C.L.Model(C.MODEL).cuda()
    mask, sha = load_mask(out, model)
    routed = arm == "Routed"
    tr = RoutedTrainer(model, mask) if routed else Trainer(model, mask)
    if routed:
        probe = torch.from_numpy(np.random.default_rng(214).integers(
            256, size=(1, 24, 64, 64), dtype=np.uint8)).cuda()
    env = T.environments()
    info = dict(seed=seed, first=T.DOMAINS[seed-1], kind="latent", block=BLOCK,
                params={k: C.L.n_params(getattr(model, k)) for k in ("eye", "hand", "predictor")},
                config=dict(env=env["discs"], court=env["court"], model=model.cfg,
                            online=dict(steps=2*T.LENGTH, batch=T.BATCH, watch=1)),
                initial_sha256=digest(tr.live))
    if expected["arm"] != "Short" or any(expected[k] != v for k, v in info.items()):
        raise ValueError("Initialization or configuration mismatch with Ordinary")
    data, streams = [], {}
    for domain in T.DOMAINS:
        frames, starts, _, streams[domain] = T.load(ordinary, domain, seed)
        windows = torch.from_numpy(frames).cuda().unfold(0, T.WIDTH, 1).movedim(-1, 1)
        data.append((windows, torch.from_numpy(starts).cuda()))
    if streams != json.loads((reference / "streams.json").read_text()):
        raise ValueError("Exposure mismatch with Ordinary")
    info.update(arm=arm, views=list(T.DOMAINS) if routed else ["Live"], mask_sha256=sha, device=torch.cuda.get_device_name(),
                torch=str(torch.__version__), cuda=torch.version.cuda)
    C.json_file(run / "info.json", info)
    C.json_file(run / "streams.json", streams)
    for view in info["views"]:
        (run / view).mkdir()
    events = np.empty((2*(T.LENGTH-T.WIDTH+1), 4), dtype=np.int32)
    totals = torch.zeros(3, device="cuda", dtype=torch.float64)
    begin = time.monotonic()
    with (run / "metrics.jsonl").open("w") as log, (run / "boundaries.jsonl").open("w") as checks:
        def boundary(t):
            row = dict(step=t, updates=tr.count, mask_sha256=sha, halves=[tr.signature(i) for i in range(2)])
            if routed:
                row["forecasts"] = tr.probe(probe)
            print(json.dumps(row), file=checks, flush=True)
            return row

        prev = boundary(0)
        for t, (d, n) in enumerate(C.plan(BLOCK, seed), 1):
            if n >= T.WIDTH-1:
                windows, starts = data[d]
                which = select(arm, d, tr.count)
                events[tr.count] = d, n+1, which, tr.halves[which].clock+1
                batch = windows.index_select(0, starts[n-T.WIDTH+1])
                totals.add_(tr.step(batch, which))
                if tr.count == prev["updates"]+1 and tr.signature(1-which) != prev["halves"][1-which]:
                    raise RuntimeError("Inactive optimizer changed on the first update of a visit")
            if t % 1000 == 0:
                elapsed = time.monotonic()-begin
                row = dict(step=t, updates=tr.count, time=elapsed, losses=(totals/tr.count).tolist(),
                           peak_bytes=torch.cuda.max_memory_allocated(), clocks=[h.clock for h in tr.halves])
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                print(f"{run.name} tick {t} {t/elapsed:.2f} tps, updates {tr.count}", flush=True)
            if t % BLOCK == 0:
                a, b = prev["updates"], tr.count
                np.testing.assert_array_equal(schedule[a:b], events[a:b, :2])
                chosen = events[a:b, 2]
                expected_half = np.arange(a, b) % 2 if arm == "Alternating" else events[a:b, 0]
                np.testing.assert_array_equal(chosen, expected_half)
                if T.digest(np.packbits(mask, bitorder="little")) != sha:
                    raise RuntimeError("Mask changed")
                now = boundary(t)
                for i, (h, before, after) in enumerate(zip(tr.halves, prev["halves"], now["halves"])):
                    if not torch.equal(h.index, torch.as_tensor(np.flatnonzero(mask if i == 0 else ~mask), device="cuda")):
                        raise RuntimeError("Device indices changed")
                    moves = np.count_nonzero(chosen == i)
                    if after["step"] != before["step"]+moves or (not moves and before != after):
                        raise RuntimeError("Optimizer freeze or clock violation")
                    if routed and not moves and now["forecasts"][i] != prev["forecasts"][i]:
                        raise RuntimeError("Inactive forecast changed")
                prev = now
            if t in C.checkpoints(BLOCK):
                if routed:
                    tr.write(run, t, sha)
                else:
                    C.save(run / "Live" / f"ckpt_{t:08d}.pt", dict(cfg=model.cfg, state=model.state_dict()))
    if len(schedule) != tr.count or tr.count != len(events) or any(h.clock*2 != tr.count for h in tr.halves):
        raise RuntimeError("Unequal update counts")
    np.save(run / "events.npy", events, allow_pickle=False)
    C.save(run / "training.pt", tr.training(sha))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ordinary", type=Path)
    parser.add_argument("--seed", type=int, choices=(1, 2))
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.out)
    elif args.arm and args.seed and args.ordinary:
        torch.use_deterministic_algorithms(True)
        with torch.cuda.stream(torch.cuda.Stream()):
            life(args.out, args.ordinary, args.arm, args.seed)
    else:
        parser.error("Training requires --arm, --seed and --ordinary")
