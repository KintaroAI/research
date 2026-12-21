"""Task 00232. A uniform pair on a 16-tick clock with no access to scene content."""
import argparse
import copy
import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import correction_model as C
import latest_model as V
import twenty_model as M

EARLY, LATE = M.STEPS, M.EXTENDED
PERIOD = 16
OPTIONS = np.array(list(itertools.combinations(range(20), 2)), dtype=np.uint8)


def pairs(count, seed, recording, draw):
    """Independent 16-tick draws. Recording zero is reserved for the training clock."""
    if seed not in (1, 2) or draw not in range(4) or recording not in (0, *V.W.OPEN_SEEDS):
        raise ValueError("Unknown clock")
    rng = np.random.default_rng([232, seed, recording, draw])
    return OPTIONS[rng.integers(len(OPTIONS), size=count)]


def schedule(seed, end):
    if end not in (60000, 480000):
        raise ValueError("Unknown training budget")
    starts = np.arange(end)
    starts = starts[starts % 500 <= 468]
    clock = pairs(end//PERIOD, seed, 0, 0)
    return starts, clock[(starts+23)//PERIOD]


class Clock(nn.Module):
    """Two equal scores above the other eighteen. The shared update applies softmax to just the pair."""
    def __init__(self):
        super().__init__()
        self.register_buffer("pair", torch.tensor([0, 1]))
        self.register_buffer("ids", torch.arange(20))

    def forward(self, history):
        return (self.pair[:, None] == self.ids).any(0).float()[None, :].expand(len(history), -1)


def load(folder, previous, seed, tick, device):
    codec, predictor, _, digest = M.initial(previous, "Solo", seed, device)
    record = torch.load(folder / f"{tick}.pt", map_location="cpu", weights_only=True)
    weights, steps = record.pop("weights"), record.pop("steps")
    expected = dict(arm="Clock", seed=seed, tick=tick, base_sha256=digest, period=16, updates=tick//500*469)
    if tick not in EARLY+LATE or record != expected or weights.shape != (20, M.C.L.n_params(predictor)):
        raise ValueError("Invalid clock checkpoint")
    _, ids = schedule(seed, 60000 if tick <= 60000 else 480000)
    np.testing.assert_array_equal(steps, np.bincount(ids[:expected["updates"]].ravel(), minlength=20))
    nets = []
    for row in weights.to(device):
        net = copy.deepcopy(predictor)
        M.bind(row, net.parameters())
        nets.append(net.eval())
    # The generic evaluator must receive the explicit schedule for every block.
    return codec, nets, nn.Identity()


def train(out, previous, latest, seed):
    run = out / f"Clock_s{seed}"
    run.mkdir(parents=True, exist_ok=False)
    codec, template, _, digest = M.initial(previous, "Solo", seed, "cuda")
    original = {key: x.cpu() for key, x in codec.state_dict().items()}
    clock = Clock().cuda()
    tr = M.Trainer(codec, template, clock)
    starts, choices = schedule(seed, 480000)
    reference = latest / f"Latest_s{seed}"
    tape = json.loads((reference / "info.json").read_text())
    np.testing.assert_array_equal(starts, np.load(reference / "starts.npy"), strict=True)
    meta = dict(arm="Clock", seed=seed, base_sha256=digest, period=PERIOD)
    info = dict(**meta, model=codec.cfg, frames=tape["frames"], prefix=tape["prefix"], steps=EARLY+LATE,
                batch=1, lr=M.LR, frozen=M.C.L.n_params(codec), per_predictor=M.C.L.n_params(template),
                bank=20, active=2, gate=0, penalty=0, rate=0, device=torch.cuda.get_device_name(),
                torch=str(torch.__version__), cuda=torch.version.cuda)
    M.C.json_file(run / "info.json", info)
    cache = torch.from_numpy(choices).long().cuda()
    trace = torch.empty((len(starts), 7), device="cuda")
    stream = hashlib.sha256()
    begin = time.monotonic()
    with (run / "metrics.jsonl").open("x") as log:
        for i in range(V.EPISODES):
            frames = V.episode(seed, i)
            stream.update(frames)
            video = torch.from_numpy(frames).cuda()
            for offset in range(469):
                j = tr.count
                if starts[j] != 500*i+offset:
                    raise ValueError("Misaligned window")
                clock.pair.copy_(cache[j])
                trace[j].copy_(tr.step(video[None, offset:offset+32]))
            tick = (i+1)*500
            if tick % 1000 == 0:
                part = slice(tr.count-938, tr.count)
                recent = trace[part].cpu().numpy()
                if (not np.isfinite(recent).all() or (recent[:, 2:4] != .5).any()
                        or (recent[:, -1] != 0).any() or not np.array_equal(np.sort(recent[:, :2], 1), choices[part])):
                    raise ValueError("Wrong pair or loss")
                row = dict(tick=tick, updates=tr.count, elapsed=time.monotonic()-begin,
                           counts=np.bincount(choices[part].ravel(), minlength=20).tolist(),
                           losses=recent[:, -3:].mean(0).tolist(), peak_bytes=torch.cuda.max_memory_allocated())
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                print(run.name, tick, tr.count, round(tr.count/row["elapsed"], 1), "updates/s", flush=True)
            if tick in EARLY+LATE:
                C.check_base(codec, original)
                counts = torch.from_numpy(np.bincount(choices[:tr.count].ravel(), minlength=20))
                if not torch.equal(counts, tr.bank.steps.cpu()) or tr.count != tick//500*469:
                    raise ValueError("Private clocks disagree")
                M.C.save(run / f"{tick}.pt", dict(**meta, tick=tick, updates=tr.count,
                         weights=tr.bank.rows[:, 0].contiguous().cpu(), steps=counts))
            if tick in (60000, 480000):
                if stream.hexdigest() != tape["prefix" if tick == 60000 else "frames"]:
                    raise ValueError("Training tape changed")
                rows = trace[:tr.count].cpu().numpy()
                np.savez(run / f"training_{tick}.npz", starts=starts[:tr.count],
                         ids=np.sort(rows[:, :2], axis=1).astype(np.uint8), gains=rows[:, 2:4], losses=rows[:, -3:])
                M.C.save(run / f"optimizers_{tick}.pt", dict(steps=tr.bank.steps,
                         moments=tr.bank.rows[:, 1:].contiguous(), gate=None))
                (run / f"ready_{tick}").write_text("ok\n")


def parity(previous, seed):
    codec, template, _, _ = M.initial(previous, "Solo", seed, "cuda")
    clock = Clock().cuda()
    tr = M.Trainer(codec, template, clock)
    nets = [copy.deepcopy(template).requires_grad_(True) for _ in range(20)]
    opts = [M.adam(x.parameters(), True) for x in nets]
    video = torch.from_numpy(V.episode(seed, 0)).cuda()
    selected = pairs(6, seed, 0, 0)
    for t in range(42):
        batch = video[None, t:t+32]
        a, b = map(int, selected[(t+23)//16])
        clock.pair.copy_(torch.tensor([a, b], device="cuda"))
        actual = tr.step(batch)
        history = codec.codes(batch[:, :24])
        nxt = history[:, -1:] + .5*(nets[a].ahead_block(history)+nets[b].ahead_block(history))
        loss = F.mse_loss(nxt, codec.codes(batch[:, 24:]))
        pix = F.mse_loss(codec.paint(nxt), batch[:, 24:].float()/255.)
        for i in (a, b):
            opts[i].zero_grad(set_to_none=True)
        (loss+pix).backward()
        for i in (a, b):
            opts[i].step()
        assert sorted(actual[:2].tolist()) == [a, b]
        torch.testing.assert_close(actual[4:6], torch.stack((loss, pix)), atol=0, rtol=0)
    for i, net in enumerate(nets):
        torch.testing.assert_close(M.flat(net.parameters()), tr.bank.rows[i, 0], atol=0, rtol=0)
        if opts[i].state:
            for j, key in enumerate(("exp_avg", "exp_avg_sq"), 1):
                ref = M.flat(opts[i].state[p][key] for p in net.parameters())
                torch.testing.assert_close(ref, tr.bank.rows[i, j], atol=0, rtol=0)
    print("Clock matches 42 direct predictor and optimizer updates exactly", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--latest", type=Path)
    p.add_argument("--seed", type=int, choices=(1, 2), required=True)
    p.add_argument("--parity", action="store_true")
    args = p.parse_args()
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.parity:
            parity(args.previous, args.seed)
        elif args.out and args.latest:
            train(args.out, args.previous, args.latest, args.seed)
        else:
            p.error("Specify --out and --latest")
