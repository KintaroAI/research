"""Tasks 00412–413. Matched training with shuffled tiles or stronger competition."""
import argparse
import copy
from functools import cache
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

from correction_model import check_base
from folio_check import require
from folio_eval import archive
import motiontime as M
from patchlearn import IDS, Pair, patch_error, weighted

BASE = "c16d6f01ef036d4786007053ab235c52c5fa7e2cade3dadb92d21c7273113ee8"
ARMS = {397: ("Shuffled",), 398: ("Ratio90", "Ratio100")}
STRENGTH = {"Shuffled": .5, "Ratio90": .8, "Ratio100": 1.}


@cache
def manifest(prior):
    raw = (prior/"SHA256RESULT").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == BASE, "Wrong vm396 archive")
    return {k: h for h, k in [line.split("  ", 1) for line in raw.decode().splitlines()]}


def verify_prior(prior, rel):
    p = prior/rel
    with p.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    require(digest == manifest(prior)[str(rel)], "Bad vm396 file")
    return p


def permute(counts, seed):
    """Random positions, but the exact multiset of both predictors' weights at each step."""
    require(counts.ndim == 2 and counts.shape[1] == 3 and (counts.sum(1) == 64).all()
            and (counts >= 0).all() and (counts == counts.round()).all(), "Invalid win counts")
    i = np.arange(64)[None]
    raw = np.where(i < counts[:, :1], 1, np.where(i < counts[:, :2].sum(1)[:, None], -1, 0))
    rng = np.random.default_rng(seed)
    x = rng.permuted(raw, axis=1).astype(np.int8)
    actual = np.stack([(x == j).sum(1) for j in (1, -1, 0)], axis=1)
    np.testing.assert_array_equal(actual, counts)
    return x.reshape(-1, 8, 8)


def normalized(win, strength):
    shift = win*strength
    raw = torch.stack((1+shift, 1-shift))
    values = raw.mean((1, 2), keepdim=True)
    return raw/torch.where(values > 0, values, 1.)


def advance(bank, labels, keep):
    """When a model loses everywhere, preserve its weights, moments and clock under capture."""
    if keep is None:
        bank.advance(labels)
        return
    old, clock = bank.rows.clone(), bank.steps.clone()
    bank.advance(labels)
    bank.rows.copy_(torch.where(keep, bank.rows, old))
    bank.steps.copy_(torch.where(keep, bank.steps, clock))


class Treatment(Pair):
    def __init__(self, codec, predictors, arm):
        super().__init__(codec, predictors, "Local")
        self.arm = arm
        self.forced = torch.zeros((8, 8), device=self.batch.device)

    def update(self):
        z = self.codec.codes(self.batch[:, :24])
        target = self.batch[:, 24:]
        predictions = [b.forward(z, self.labels, self.share) for b in self.banks]
        codes = self.codec.codes(target)
        pixels = [(self.codec.paint(f)-target.float()/255.).square() for f in predictions]
        with torch.no_grad():
            win = torch.sign(patch_error(pixels[1])-patch_error(pixels[0]))[0]
            source = self.forced if self.arm == "Shuffled" else win
            masks = normalized(source, STRENGTH[self.arm])
        losses = []
        for bank, guess, image, mask in zip(self.banks, predictions, pixels, masks, strict=True):
            loss = weighted((guess-codes).square(), image, mask)
            loss.backward()
            advance(bank, self.labels, mask.any() if self.arm == "Ratio100" else None)
            losses.append(loss.detach())
        return torch.stack((*losses, (win > 0).sum(), (win < 0).sum(), (win == 0).sum()))


def parity(codec, predictors, arm, movie, maps):
    """Compare the first 12 steps including CUDA graph replay with standalone AdamW."""
    tr = Treatment(codec, predictors, arm)
    nets = [copy.deepcopy(v).requires_grad_(True) for v in predictors]
    opts = [torch.optim.AdamW(n.parameters(), lr=3e-5, fused=True, capturable=True, weight_decay=0.)
            for n in nets]
    clocks = [0, 0]
    for step in range(12):
        x = movie[:1, step:step+32]
        if maps is not None:
            tr.forced.copy_(maps[step])
        actual = tr.step(x)
        z = codec.codes(x[:, :24])
        goal = codec.codes(x[:, 24:])
        codes = [z[:, -1:]+n.ahead_block(z) for n in nets]
        pixels = [(codec.paint(c)-x[:, 24:].float()/255.).square() for c in codes]
        a, b = [p.detach().view(1, 8, 8, 8, 8, 8).mean((1, 3, 5))[0] for p in pixels]
        counts = torch.stack([(a < b).sum(), (a > b).sum(), (a == b).sum()])
        torch.testing.assert_close(counts.float(), actual[2:], rtol=0, atol=0)
        chosen = maps[step] if maps is not None else torch.sign(b-a)
        for j, opt in enumerate(opts):
            # Derive the relative weights without using the trainer's mask routine.
            diff = chosen if j == 0 else -chosen
            ratio = {"Shuffled": .75, "Ratio90": .9, "Ratio100": 1.}[arm]
            raw = torch.where(diff > 0, 2*ratio, torch.where(diff < 0,
                              float(np.float32(1)-np.float32(2*ratio-1)), 1.))
            if not raw.any():
                require(actual[j].item() == 0, "Empty winner loss")
                continue
            raw /= raw.mean()
            grid = raw.reshape(4, 2, 4, 2).mean((1, 3))
            image = raw[:, None, :, None].expand(8, 8, 8, 8).reshape(64, 64)
            loss = ((codes[j]-goal).square()*grid).mean()+(pixels[j]*image).mean()
            torch.testing.assert_close(loss.detach(), actual[j], rtol=0, atol=0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            clocks[j] += 1
    for n, opt, bank, clock in zip(nets, opts, tr.banks, clocks, strict=True):
        expect = [parameters_to_vector(n.parameters())]
        for key in ("exp_avg", "exp_avg_sq"):
            expect.append(parameters_to_vector(opt.state[p][key] for p in n.parameters()))
        torch.testing.assert_close(bank.rows[0], torch.stack(expect).detach(), rtol=0, atol=0)
        require(bank.steps.item() == clock, "Clock mismatch")
    print(arm, "12 steps matched", clocks, flush=True)


def train(out, vision, bank, prior, study):
    seeds = [M.parent(bank, number) for number in IDS]
    for world in M.PARENTS:
        frames, meta = M.tape(world)
        require(json.loads(verify_prior(prior, f"{world}/inputs.json").read_text()) == meta,
                "Different stream")
        base = out/world
        base.mkdir(parents=True, exist_ok=False)
        archive(base/"inputs.json", meta, False)
        video = torch.from_numpy(frames).cuda()
        maps = None
        if study == 397:
            q = np.load(verify_prior(prior, f"{world}/Local/training.npy"), allow_pickle=False)
            require(q.shape == (M.updates(24000), 5), "Bad source length")
            pattern = permute(q[:, 2:], [412, list(M.PARENTS).index(world)])
            archive(base/"assigned.npy", pattern, False)
            maps = torch.from_numpy(pattern).cuda().float()
        for arm in ARMS[study]:
            dest = base/arm
            dest.mkdir()
            (codec, a), (_, b) = [M.start(vision, v, 4) for _, v, _ in seeds]
            fixed = {k: x.cpu().clone() for k, x in codec.state_dict().items()}
            parity(codec, (a, b), arm, video, maps)
            tr = Treatment(codec, (a, b), arm)
            trace = torch.empty((M.updates(24000), 5), device="cuda")
            info = dict(world=world, arm=arm, parents=[s[0] for s in seeds], frames=meta["sha256"],
                        ticks=M.TICKS, device=torch.cuda.get_device_name(),
                        torch=str(torch.__version__), cuda=torch.version.cuda, saves={})
            start = time.monotonic()
            for t in range(24001):
                if t in M.TICKS:
                    check_base(codec, fixed)
                    clocks = [int(b.steps.item()) for b in tr.banks]
                    expected = [tr.count, tr.count]
                    if arm == "Ratio100":
                        lost = (trace[:tr.count, 2:4] == 64).sum(0).tolist()
                        expected = [tr.count-lost[1], tr.count-lost[0]]
                    require(tr.count == M.updates(t) and clocks == expected, "Bad clocks")
                    rows = np.stack([b.rows[0].detach().cpu().numpy() for b in tr.banks])
                    require(np.isfinite(rows).all() and (rows[:, 2] >= 0).all(), "Bad optimizer")
                    archive(dest/f"weights_{t}.npy", rows[:, 0], False)
                    row = dict(steps=tr.count, clocks=clocks, seconds=time.monotonic()-start,
                               sha256=[hashlib.sha256(v).hexdigest() for v in rows[:, 0]])
                    info["saves"][str(t)] = row
                    if t == M.TICKS[-1]:
                        require(torch.isfinite(trace).all() and (trace[:, 2:].sum(1) == 64).all(),
                                "Bad training trace")
                        archive(dest/"training.npy", trace.cpu().numpy(), False)
                        archive(dest/"moments.npy", rows[:, 1:], False)
                        archive(dest/"info.json", info, False)
                    archive(dest/f"state_{t}.json", row, False)
                    print(world, arm, t, clocks, round(row["seconds"], 2), flush=True)
                i, j = divmod(t, M.LENGTH)
                if j >= M.OFFSET:
                    index = tr.count
                    if maps is not None:
                        tr.forced.copy_(maps[index])
                    trace[index].copy_(tr.step(video[i:i+1, j-M.OFFSET:j+1]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "bank", "prior"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--study", type=int, choices=ARMS, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(parser.parse_args()))
