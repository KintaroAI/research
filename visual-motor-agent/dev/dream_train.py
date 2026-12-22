"""Rehearse a frozen model's imagined continuations of current observations.

The learning process only opens the original model, vision and, when resuming,
its own optimization state. Evaluation runs as a separate command.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.functional import mse_loss

from trace_train import original, data, T, shared_vision, check_base

CHECKS = (0, 500, 3000, 6000, 12000, 24000)
FORK = 900480
METHODS = ("latent", "fragments")


def steps(tick, stride):
    if tick % 500 or not 0 <= tick <= 48000 or stride < 1:
        raise ValueError("Invalid time or interval")
    new = tick//500*469
    return new + (new+stride-1)//stride


def current(ep):
    """Only the incoming stream can supply observations. Never regenerate prior A."""
    if not 0 <= ep < 96:
        raise ValueError("Invalid incoming episode")
    x = data.frames("D", ep, None)
    if x.shape != (500, 64, 64) or x.dtype != np.uint8:
        raise ValueError("Wrong incoming episode")
    return x


@torch.no_grad()
def imagine(codec, teacher, cue, method):
    """Consume only the 24 already visible frames, with no student feedback."""
    if method != "latent" or cue.shape[1] != 24:
        raise ValueError("Expected a known method and a 24-frame cue")
    z = codec.codes(cue)
    blocks = []
    for _ in range(4):
        block = z[:, -1:] + teacher.ahead_block(z)
        blocks.append(block)
        z = torch.cat((z[:, 2:], block), dim=1)
    return torch.cat(blocks, dim=1)


def patches(frame, grid):
    """Split one square image into a row-major view of the vision grid."""
    h = frame.shape[-1]//grid
    return frame.reshape(grid, h, grid, h).transpose(1, 2).reshape(grid*grid, h, h)


@torch.no_grad()
def correspondence(codec, teacher, cue):
    """Infer one spatial lookup and its cadence from the first visible cue."""
    if cue.shape != (1, 24, 64, 64) or cue.dtype != torch.uint8:
        raise ValueError("Expected the first 24 observed frames")
    changed = (cue[0, 1:] != cue[0, :-1]).flatten(1).any(1)
    changes = changed.nonzero().flatten().tolist()
    if len(changes) < 2:
        raise ValueError("Need two visible changes to estimate timing")
    period = changes[-1]-changes[-2]
    age = len(changed)-1-changes[-1]
    if age >= period or any(b-a != period for a, b in zip(changes, changes[1:])):
        raise ValueError("No consistent timing in the visible cue")
    z = codec.codes(cue)
    forecast = codec.paint(z[:, -1:]+teacher.ahead_block(z))
    if period > forecast.shape[1] or not torch.isfinite(forecast).all():
        raise ValueError("No usable forecast at the measured interval")
    grid = math.isqrt(codec.cfg["tokens"])
    source = patches(cue[0, -1].float()/255, grid)
    predicted = patches(forecast[0, period-1], grid)
    costs = (predicted[:, None]-source[None]).square().flatten(2).mean(2)
    return period, age, costs.argmin(1)


class Fragments:
    """Retain the inferred patch indices for one episode. No frame cache."""

    def __init__(self, live, teacher):
        self.live, self.teacher = live, teacher
        self.grid = math.isqrt(live.codec.cfg["tokens"])
        self.count = 0

    def begin(self, cue):
        period, self.age, indices = correspondence(self.live.codec, self.teacher, cue)
        # Precompute the repeated index lookups for all possible phases.
        powers = [torch.arange(indices.numel(), device=indices.device)]
        for _ in range((period-1+32)//period):
            powers.append(powers[-1][indices])
        ticks = torch.arange(1, 32+period, device=indices.device)
        self.lookup = torch.stack(powers)[ticks//period]
        self.period = period
        return np.array([period, *indices.tolist()], dtype=np.int64)

    def frames(self, cue, offset):
        if cue.shape != self.live.batch[:, :24].shape or cue.dtype != torch.uint8:
            raise ValueError("Expected only the current visible history")
        phase = (self.age+offset) % self.period
        ids = self.lookup[phase:phase+32]
        tiles = patches(cue[0, -1], self.grid)[ids]
        g, h = self.grid, tiles.shape[-1]
        return tiles.view(32, g, g, h, h).transpose(2, 3).reshape_as(self.live.batch)

    def step(self, cue, offset):
        self.count += 1
        generated = self.frames(cue, offset)
        if self.count == 1:
            self.sample = generated.clone()
        return self.live.step(generated)[2:4]


class Rehearsal:
    """Capture a second update on the same parameters, Adam moments and clock."""

    def __init__(self, live, teacher, method):
        self.live, self.teacher, self.method = live, teacher, method
        self.cue = torch.empty_like(live.batch[:, :24])
        self.count = 0
        self.graph = None

    def update(self):
        codec, bank = self.live.codec, self.live.bank
        z = imagine(codec, self.teacher, self.cue, self.method)
        if self.count == 1:
            self.sample = codec.paint(z).detach().clone()
        target = z[:, 6:]
        predicted = bank.forward(z[:, :6], self.live.labels, self.live.share)
        code = mse_loss(predicted, target)
        pixel = mse_loss(codec.paint(predicted), codec.paint(target))
        (code+pixel).backward()
        bank.advance(self.live.labels)
        return torch.stack((code, pixel)).detach()

    def step(self, cue):
        if cue.shape != self.cue.shape or cue.dtype != torch.uint8:
            raise ValueError("Only the observed history can cue rehearsal")
        self.cue.copy_(cue)
        self.count += 1
        if self.count <= 5:
            return self.update()
        if self.graph is None:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.output = self.update()
        self.graph.replay()
        return self.output


def parity(trainer, replay, stride, rate):
    """Check the CUDA updates against ordinary per-tensor AdamW on the same stream."""
    bank = trainer.bank
    codec = trainer.codec
    net = copy.deepcopy(replay.teacher).requires_grad_(True)
    opt = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=0., fused=True, capturable=True)
    start = 0
    for p in net.parameters():
        end = start+p.numel()
        opt.state[p] = dict(step=bank.steps[0].clone(), exp_avg=bank.rows[0, 1, start:end].clone().view_as(p),
                            exp_avg_sq=bank.rows[0, 2, start:end].clone().view_as(p))
        start = end
    batch = torch.from_numpy(current(0)).cuda()
    fragments = isinstance(replay, Fragments)
    if fragments:
        replay.begin(batch[None, :24])
    for k in range(32):
        j, offset = divmod(k, stride+1)
        i = j*stride+max(0, offset-1)
        cue = batch[None, i:i+24]
        if offset or fragments:
            if offset:
                x = batch[None, i:i+32]
                got = trainer.step(x)[2:4]
            else:
                x = replay.frames(cue, i)
                got = replay.step(cue, i)
            h, z, target = codec.codes(x[:, :24]), codec.codes(x[:, 24:]), x[:, 24:].float()/255
        else:
            got = replay.step(cue)
            y = imagine(codec, replay.teacher, cue, replay.method)
            h, z, target = y[:, :6], y[:, 6:], codec.paint(y[:, 6:])
        pred = h[:, -1:] + net.ahead_block(h)
        loss = torch.stack(((pred-z).square().mean(), (codec.paint(pred)-target).square().mean()))
        torch.testing.assert_close(loss.detach(), got, rtol=0, atol=0)
        loss.sum().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        for idx, key in enumerate((None, "exp_avg", "exp_avg_sq")):
            ref = T.M.flat([p if key is None else opt.state[p][key] for p in net.parameters()])
            torch.testing.assert_close(bank.rows[0, idx], ref, atol=0, rtol=0)
        if bank.steps.item() != FORK+k+1:
            raise ValueError("Clock mismatch")
    if trainer.capture is None or (not fragments and replay.graph is None):
        raise ValueError("Parity did not exercise the CUDA updates")
    print("Matched 32 independent updates including losses, weights, moments and clocks", flush=True)


def train(out, vision, discs, method, stride, lr, extend=False, check=False):
    if not np.isfinite(lr) or lr <= 0 or stride not in (1, 2, 4):
        raise ValueError("Invalid rate or replay spacing")
    codec, teacher, live = T.setup("Pixels", vision, None)
    base, source = original(discs, 960000)
    if base["updates"] != FORK:
        raise ValueError("Wrong fork clock")
    T.M.bind(base["weights"].cuda(), teacher.parameters())
    frozen = {k: x.cpu() for k, x in codec.state_dict().items()}
    folder = out/"Run"
    tick0, end = (24000, 48000) if extend else (0, 24000)
    state = T.checkpoint(folder, tick0, "Pixels") if extend else base
    bank = live.bank
    bank.rows[0, 0].copy_(state["weights"])
    bank.rows[0, 1:].copy_(state["moments"])
    bank.steps.fill_(state["updates"])
    for group in bank.opt.param_groups:
        group["lr"] = lr
    fragments = method == "fragments"
    replay = Fragments(live, teacher) if fragments else Rehearsal(live, teacher, method)

    def immutable():
        check_base(codec, frozen)
        torch.testing.assert_close(T.M.flat(teacher.parameters()).cpu(), base["weights"], atol=0, rtol=0)
        if any(p.requires_grad or p.grad is not None for p in teacher.parameters()):
            raise ValueError("Teacher must remain frozen")

    if check:
        parity(live, replay, stride, lr)
        immutable()
        return
    info = dict(seed=1, stride=stride, lr=lr, prior_updates=FORK, mode="Pixels", method=method,
                base_sha256=shared_vision.SHA256, model=codec.cfg, source=source,
                device=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda)
    losses = bank.rows.new_empty((steps(end, stride), 2))
    hashes = np.empty((end//500, 32), np.uint8)
    index = steps(tick0, stride)
    if extend:
        if not (out/"confirm.flag").is_file():
            raise ValueError("Missing confirmation authorization")
        if json.loads((folder/"info.json").read_text()) != dict(info, saves=list(CHECKS)):
            raise ValueError("Previous trial mismatch")
        with np.load(folder/"training.npz", allow_pickle=False) as trace:
            hashes[:48] = trace["sha256"]
            losses[:index].copy_(torch.from_numpy(trace["losses"]))
        if (state["updates"] != FORK+index
                or state["input_sha256"] != hashlib.sha256(hashes[:48]).hexdigest()):
            raise ValueError("Invalid restart")
    else:
        folder.mkdir(parents=True, exist_ok=False)
    if fragments:
        (folder/"maps").mkdir(exist_ok=extend)
    clock = time.monotonic()

    def save(t):
        immutable()
        completed = index-steps(tick0, stride)
        incoming = (t-tick0)//500*469
        if (index != steps(t, stride) or bank.steps.item() != FORK+index
                or replay.count != completed-incoming
                or live.count != (completed if fragments else incoming)
                or any(g["lr"] != lr for g in bank.opt.param_groups)):
            raise ValueError("Wrong update count or learning rate")
        if not torch.isfinite(bank.rows).all() or not torch.isfinite(losses[:index]).all():
            raise ValueError("Nonfinite training state")
        with (folder/f"{t}.pt").open("xb") as f:
            torch.save(dict(mode="Pixels", seed=1, base_sha256=shared_vision.SHA256, tick=t,
                            input_sha256=hashlib.sha256(hashes[:t//500]).hexdigest(),
                            updates=FORK+index, weights=bank.rows[0, 0].cpu(),
                            moments=bank.rows[0, 1:].cpu()), f)
        print("D ticks", t, "updates", index, "seconds", round(time.monotonic()-clock, 2), flush=True)

    if not extend:
        save(0)
    for ep in range(tick0//500, end//500):
        x = current(ep)
        hashes[ep] = np.frombuffer(hashlib.sha256(x).digest(), np.uint8)
        batch = torch.from_numpy(x).cuda()
        if fragments:
            diagnostic = replay.begin(batch[None, :24])
            with (folder/"maps"/f"{ep}.npy").open("xb") as f:
                np.save(f, diagnostic)
        for j in range(469):
            window = batch[None, j:j+32]
            if (469*ep+j) % stride == 0:
                cue = window[:, :24]
                losses[index].copy_(replay.step(cue, j) if fragments else replay.step(cue))
                if index == 0:
                    sample = replay.sample[0]
                    if not fragments:
                        sample = (sample*255).round().clamp(0, 255).byte()
                    sample = sample.cpu().numpy()
                    np.savez(folder/"sample.npz", cue=x[:24], generated=sample)
                if replay.count == 1:
                    del replay.sample
                index += 1
            losses[index].copy_(live.step(window)[2:4])
            index += 1
        t = 500*(ep+1)
        if t in CHECKS or t == end:
            save(t)
    info["saves"] = [*CHECKS, 48000] if extend else list(CHECKS)
    (folder/"info.json").write_text(json.dumps(info, indent=2)+"\n")
    np.savez(folder/"training.npz", losses=losses.cpu().numpy(), sha256=hashes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "discs"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--stride", type=int, required=True)
    p.add_argument("--lr", type=float, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--extend", action="store_true")
    mode.add_argument("--parity", dest="check", action="store_true")
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
