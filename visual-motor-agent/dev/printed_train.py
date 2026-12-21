"""Task 00234. Train one four-frame encoder and decoder on three visual streams."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import latent_wm as L
from worlds_train import MODEL
from world.printed_world import BLANK, DEFAULT_CORPUS, PrintedWorld, render


DOMAINS = ("court", "discs", "text")
OFFSET, LENGTH, NATURAL, EPISODE, CELL = 120000, 32000, 24000, 500, 16
SAVES = (10000, 20000, 30000, 40000)
BATCH, CLIP = 16, 4
SEED = 1
HASHES = dict(court="ac2b22354af6834d264982e46d01315d630c93766dcfaa6f8500bc44a90c3c44",
              discs="3ec2dc53228419c39e7a5a12a7f3aed190cc28f76f736e81d02e684c9067886e",
              text="028f3173e7b9e9562077d1fcf6d6dadfb7152a5db3e8896eb126236e5aa7de62")


def digest(a):
    return hashlib.sha256(a).hexdigest()


def prepare(tapes, corpus, out):
    """Reserve the same part of all three training streams. Cache only the selected frames."""
    out.mkdir(exist_ok=True, parents=True)
    world = PrintedWorld("train", CELL, corpus)
    rng = np.random.default_rng([234, SEED])
    extra = rng.permutation(np.arange(LENGTH-NATURAL) % BLANK)
    text = np.concatenate((world.codes[OFFSET:OFFSET+NATURAL], extra))
    for domain in DOMAINS:
        if domain == "text":
            data = np.concatenate([render(chunk, CELL) for chunk in np.split(text, LENGTH//EPISODE)])
        else:
            path = tapes / "tapes" / (domain+"_s1") / "frames.npy"
            data = np.load(path, mmap_mode="r")[OFFSET:OFFSET+LENGTH].copy()
        if data.shape != (LENGTH, 64, 64) or data.dtype != np.uint8:
            raise ValueError("Expected a 32k grayscale stream")
        np.save(out / f"{domain}.npy", data, allow_pickle=False)
        print(domain, digest(data))


def draws():
    """Uniform clip starts for each world. The last three starts of each episode are invalid."""
    candidates = np.arange(LENGTH)
    candidates = candidates[candidates % EPISODE <= EPISODE-CLIP]
    return np.random.default_rng([SEED, 234]).choice(candidates, (SAVES[-1], len(DOMAINS), BATCH))


def vision(device):
    torch.manual_seed(SEED)
    model = L.Model(MODEL)
    del model.predictor
    return model.to(device)


def load(out, tick, device):
    """Strictly load only a shared encoder and decoder. Every returned weight is frozen."""
    if tick not in SAVES:
        raise ValueError("Unknown vision checkpoint")
    data = torch.load(out / f"vision_{tick}.pt", map_location="cpu", weights_only=True)
    model = vision("cpu")
    state = data.pop("state")
    if data != dict(tick=tick, seed=SEED, model=model.cfg, cell=CELL, domains=DOMAINS):
        raise ValueError("Wrong vision checkpoint")
    model.load_state_dict(state)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Nonfinite model")
    return model.to(device).eval().requires_grad_(False)


def objective(images, target):
    """Apply the same temporal contrast weighting to every clip. Worlds carry equal mass."""
    motion = target.amax(1, keepdim=True) - target.amin(1, keepdim=True)
    weight = (1 + 8*motion).expand_as(target)
    group = (len(DOMAINS), -1)
    return ((images-target).square()*weight).view(group).sum(1) / weight.reshape(group).sum(1)


class Training:
    def __init__(self, model, graph):
        self.model, self.graph = model, graph
        self.opt = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=0.,
                                     capturable=True, fused=True)
        self.buffer = torch.empty((len(DOMAINS)*BATCH, CLIP, 64, 64), dtype=torch.uint8, device="cuda")
        self.age = 0
        self.capture = None

    def decay(self):
        self.opt.param_groups[0]["lr"] = .0001
        # A captured graph contains the old scalar learning rate.
        self.age = 0
        self.capture = None

    def update(self):
        self.opt.zero_grad(set_to_none=True)
        images = self.model.paint(self.model.codes(self.buffer))
        costs = objective(images, self.buffer.float()/255)
        costs.mean().backward()
        self.opt.step()
        return costs.detach()

    def step(self, batch):
        self.buffer.copy_(batch)
        self.age += 1
        if self.age <= 5 or not self.graph:
            return self.update()
        if self.capture is None:
            self.capture = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.capture, stream=torch.cuda.current_stream()):
                self.loss = self.update()
        self.capture.replay()
        return self.loss


def parity():
    """Match direct steps on each side of the change of learning rate."""
    direct, replay = (Training(vision("cuda"), graph) for graph in (False, True))
    rng = torch.Generator(device="cuda").manual_seed(234)
    for i in range(32):
        if i == 16:
            direct.decay()
            replay.decay()
        batch = torch.randint(256, direct.buffer.shape, generator=rng, device="cuda", dtype=torch.uint8)
        a, b = direct.step(batch), replay.step(batch)
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        for p, q in zip(direct.model.parameters(), replay.model.parameters(), strict=True):
            torch.testing.assert_close(p, q, atol=0, rtol=0)
            for k, x in direct.opt.state[p].items():
                torch.testing.assert_close(x, replay.opt.state[q][k], atol=0, rtol=0)
    print("Matched 32 direct updates, including optimizer states and both rates")


def train(cache, out):
    out.mkdir(parents=True, exist_ok=True)
    starts = draws()
    data = np.stack([np.load(cache / f"{d}.npy", allow_pickle=False) for d in DOMAINS])
    if data.shape != (3, LENGTH, 64, 64) or data.dtype != np.uint8:
        raise ValueError("Expected three grayscale tapes")
    hashes = {d: digest(x) for d, x in zip(DOMAINS, data, strict=True)}
    if hashes != HASHES:
        raise ValueError(f"Changed pixels {hashes}")
    model = vision("cuda")
    trainer = Training(model, True)
    record = dict(seed=SEED, domains=DOMAINS, cell=CELL, model=model.cfg)
    info = dict(**record, saves=SAVES, frames=hashes, starts=digest(starts),
                parameters=L.n_params(model), torch=torch.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name())
    with (out / "vision.json").open("x") as f:
        json.dump(info, f, indent=2)
    np.save(out / "starts.npy", starts, allow_pickle=False)
    positions = torch.from_numpy(starts + LENGTH*np.arange(3)[None, :, None]).cuda()
    bank = torch.from_numpy(data.reshape(-1, 64, 64)).cuda()
    offsets = torch.arange(CLIP, device="cuda")
    losses = torch.empty(SAVES[-1], 3, device="cuda")
    begin = time.monotonic()
    for i in range(SAVES[-1]):
        if i == 30000:
            trainer.decay()
        clips = bank.index_select(0, (positions[i].view(-1, 1)+offsets).flatten())
        losses[i].copy_(trainer.step(clips.view_as(trainer.buffer)))
        tick = i+1
        if tick % 1000 == 0:
            last = losses[tick-1000:tick].mean(0).cpu().numpy()
            if not np.isfinite(last).all():
                raise ValueError("Nonfinite training loss")
            print(tick, last, round(time.monotonic()-begin, 2), "seconds", flush=True)
        if tick in SAVES:
            state = {k: v.cpu() for k, v in model.state_dict().items()}
            if any(trainer.opt.state[p]["step"].item() != tick for p in model.parameters()):
                raise ValueError("Missing optimizer step")
            tmp = out / "vision.tmp"
            torch.save(dict(**record, tick=tick, state=state), tmp)
            tmp.replace(out / f"vision_{tick}.pt")
    np.save(out / "losses.npy", losses.cpu().numpy(), allow_pickle=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "parity", "train"))
    p.add_argument("--tapes", type=Path)
    p.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    p.add_argument("--cache", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.mode == "prepare":
        prepare(args.tapes, args.corpus, args.cache)
    else:
        torch.use_deterministic_algorithms(True)
        with torch.cuda.stream(torch.cuda.Stream()):
            if args.mode == "parity":
                parity()
            else:
                train(args.cache, args.out)
