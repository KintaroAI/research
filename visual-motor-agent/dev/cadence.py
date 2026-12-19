"""Task 00207. Train Eight with repeated world switches and passive weight averages."""
import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters

import cadence_tape as T
import latent_wm as L
from worlds_train import MODEL


BLOCKS = {"Short": 2000, "Long": 20000, "Tick": 1, "Balance": 2000}
HALVES = (1000, 7000, 20000, 100000)
DELAY = 512
ENDS = (160000, 200000, 240000)


def checkpoints(block, ends=ENDS):
    return tuple(t for end in ends for t in (end - block, end))


def rate(half, pulses=1):
    return -math.expm1(-math.log(2) * pulses / half)


def plan(block, seed, length=T.LENGTH):
    """Global tick order with 0-based stream and frame indices."""
    if length % block or seed not in (1, 2):
        raise ValueError("Unbalanced schedule")
    for i in range(2 * length):
        yield (i // block + seed - 1) % 2, i // (2 * block) * block + i % block


def flags(success, n):
    return bool(success[n]), bool(n >= DELAY + T.WIDTH - 1 and success[n-DELAY])


def save(path, data):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    os.replace(tmp, path)


def json_file(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


class Balance:
    """Track average squared post-GELU activity. Adjust only the incoming rows."""
    def __init__(self, model):
        self.layers = [b.mlp[0] for b in model.predictor.blocks]
        self.power = self.layers[0].weight.new_zeros(len(self.layers), self.layers[0].out_features)
        for i, b in enumerate(model.predictor.blocks):
            b.mlp[1].register_forward_hook(self.track(i))

    def track(self, i):
        @torch.no_grad()
        def update(module, args, output):
            self.power[i].lerp_(output.square().mean((0, 1)), rate(1000))
        return update

    @torch.no_grad()
    def adjust(self):
        # A unit at double the layer RMS gets about 0.07% less input per adjustment.
        rms = self.power.clamp_min(1e-12).sqrt()
        ratio = rms.mean(1, keepdim=True) / rms
        gains = (0.001 * ratio.log().clamp(-1., 1.)).exp()
        for layer, gain in zip(self.layers, gains):
            layer.weight.mul_(gain[:, None])
            layer.bias.mul_(gain)


class Averages:
    """Flat storage keeps the FP64 filters cheap. Only live parameters take gradients."""
    def __init__(self, model, reward, *, halves=HALVES, feedback=None):
        self.model = model
        self.live = parameters_to_vector(model.parameters()).detach()
        vector_to_parameters(self.live, model.parameters())
        self.rates = {f"H{h}": rate(h) for h in halves}
        self.feedback = feedback
        if feedback is not None:
            half, decay = feedback
            if half not in halves or decay <= 0 or reward:
                raise ValueError("Feedback requires an unmodulated slow copy and positive decay half-life")
        if reward:
            self.rates.update(Reward=rate(7000), Control=rate(7000))
        self.values = {k: self.live.double() for k in self.rates}

    @torch.no_grad()
    def advance(self, reward=False, control=False):
        current = self.live.double()
        for label, alpha in self.rates.items():
            if (label == "Reward" and reward) or (label == "Control" and control):
                alpha = rate(7000, 32)
            self.values[label].lerp_(current, alpha)
        if self.feedback is not None:
            # U is the provisional AdamW result. Retain only part of U - S_new.
            half, decay = self.feedback
            self.live.copy_(current.lerp_(self.values[f"H{half}"], rate(decay)))

    def write(self, run, tick):
        for view in ("Live", *self.values):
            if view == "Live":
                state = self.model.state_dict()
            else:
                vec = self.values[view].float()
                state = {}
                start = 0
                for key, p in self.model.named_parameters():
                    end = start + p.numel()
                    state[key] = vec[start:end].view_as(p)
                    start = end
                if start != vec.numel() or state.keys() != self.model.state_dict().keys():
                    raise ValueError("Unexpected parameters or buffers")
            save(run / view / f"ckpt_{tick:08d}.pt", dict(cfg=self.model.cfg, state=state))


def update(m, opts, frames):
    """Graph-safe latent_wm.update for the joint Eight configuration, no host diagnostics."""
    pixels = frames.float() / 255.
    past = m.codes(frames[:, :-8])
    want = m.codes(frames[:, -8:])
    paint = F.mse_loss(m.paint(torch.cat((past, want), 1)), pixels)
    nxt = m.block_codes(past)
    code = F.mse_loss(nxt, want.detach())
    pix = F.mse_loss(m.paint(nxt), pixels[:, -8:])
    ae, pp = m.painters(), list(m.predictor.parameters())
    ge = torch.autograd.grad(paint + pix, ae, retain_graph=True)
    gp = torch.autograd.grad(code + pix, pp)
    for p, g in zip(ae + pp, ge + gp):
        p.grad = g
    for opt in opts:
        opt.step()
    return torch.stack((paint, code, pix)).detach()


class Trainer:
    def __init__(self, model, arm, graph=True, *, halves=HALVES, feedback=None):
        self.model = model
        self.average = Averages(model, arm == "Short", halves=halves, feedback=feedback)
        self.balance = Balance(model) if arm == "Balance" else None
        self.opts = tuple(torch.optim.AdamW(ps, lr=model.cfg["lr"], weight_decay=0.,
                                           capturable=graph, fused=graph)
                          for ps in (model.painters(), model.predictor.parameters()))
        self.batch = self.average.live.new_empty((T.BATCH, T.WIDTH, 64, 64), dtype=torch.uint8)
        self.graph = graph
        self.capture = None
        self.warm = self.count = 0

    def step(self, batch, reward=False, control=False):
        self.batch.copy_(batch)
        if not self.graph or self.warm < 5:
            losses = update(self.model, self.opts, self.batch)
            self.warm += 1
        else:
            if self.capture is None:
                # Capture records GPU operations. First replay performs the sixth real update.
                self.capture = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.capture, stream=torch.cuda.current_stream()):
                    self.captured = update(self.model, self.opts, self.batch)
            self.capture.replay()
            losses = self.captured
        self.count += 1
        if self.balance is not None and self.count % 100 == 0:
            self.balance.adjust()
        self.average.advance(reward, control)
        return losses


def life(out, arm, seed, limit=2*T.LENGTH, *, block=None, ends=ENDS, halves=HALVES,
         feedback=None, tape_length=T.LENGTH):
    block = BLOCKS[arm] if block is None else block
    if not 0 < limit <= 2*tape_length or tape_length % block:
        raise ValueError("Schedule exceeds the available tape or leaves an incomplete block")
    run = out / f"{arm}_s{seed}"
    run.mkdir(parents=True, exist_ok=True)
    if any(run.iterdir()):
        raise FileExistsError("Use an empty run folder")
    torch.manual_seed(seed)
    model = L.Model(MODEL).cuda()
    tr = Trainer(model, arm, halves=halves, feedback=feedback)
    views = ["Live", *tr.average.values]
    for view in views:
        (run / view).mkdir()
    env = T.environments()
    streams, data = {}, []
    for domain in T.DOMAINS:
        frames, starts, success, record = T.load(out, domain, seed, length=tape_length)
        if limit < 2*tape_length and limit == ends[-1]:
            # Only the prefix this schedule can reach belongs to its exposure record.
            frames = frames[:limit//2]
            starts = starts[:len(frames)-T.WIDTH+1]
            record = dict(ticks=len(frames), updates=len(starts),
                          frames=T.digest(frames), replay=T.digest(starts))
        streams[domain] = record
        # The sliding window is a view. Only rows drawn from the observed prefix are read.
        images = torch.from_numpy(frames).cuda()
        windows = images.unfold(0, T.WIDTH, 1).movedim(-1, 1)
        data.append((windows, torch.from_numpy(starts).cuda(), success))
    info = dict(arm=arm, seed=seed, first=T.DOMAINS[seed-1], kind="latent", block=block, views=views,
                params={k: L.n_params(getattr(model, k)) for k in ("eye", "hand", "predictor")},
                config=dict(env=env["discs"], court=env["court"], model=model.cfg,
                            online=dict(steps=limit, batch=T.BATCH, watch=1)),
                initial_sha256=T.digest(tr.average.live.detach().cpu().numpy()),
                device=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda)
    if feedback is not None:
        info["feedback"] = dict(transfer=feedback[0], decay=feedback[1])
    json_file(run / "info.json", info)
    begin = time.monotonic()
    events = np.empty((limit, 4), dtype=np.int32)
    totals = torch.zeros(3, device="cuda", dtype=torch.float64)
    hits = delayed = 0
    for_save = checkpoints(block, ends)
    with (run / "metrics.jsonl").open("w") as log:
        for t, (d, n) in enumerate(plan(block, seed, tape_length), 1):
            windows, starts, success = data[d]
            if n >= T.WIDTH - 1:
                reward, control = flags(success, n) if arm == "Short" and d == 0 else (False, False)
                hits += reward
                delayed += control
                events[tr.count] = d, n+1, reward, control
                batch = windows.index_select(0, starts[n-T.WIDTH+1])
                totals.add_(tr.step(batch, reward, control))
            if t % 1000 == 0 or t == limit:
                losses = (totals / max(tr.count, 1)).tolist()
                elapsed = time.monotonic()-begin
                row = dict(step=t, updates=tr.count, time=elapsed, reward=hits, control=delayed,
                           losses=losses, peak_bytes=torch.cuda.max_memory_allocated())
                if tr.balance is not None:
                    rms = tr.balance.power.sqrt()
                    row["activity_cv"] = (rms.std(1) / rms.mean(1)).tolist()
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                print(f"{run.name} tick {t} {t/elapsed:.2f} tps, updates {tr.count}", flush=True)
            if t in for_save:
                tr.average.write(run, t)
            if t == limit:
                break
    np.save(run / "events.npy", events[:tr.count], allow_pickle=False)
    for opt in tr.opts:
        for p in opt.param_groups[0]["params"]:
            if opt.state[p]["step"].item() != tr.count:
                raise RuntimeError("Optimizer did not advance once per update")
    save(run / "training.pt", dict(state=model.state_dict(), optimizers=[o.state_dict() for o in tr.opts],
                                   averages=tr.average.values, updates=tr.count,
                                   activity=tr.balance.power if tr.balance is not None else None))
    if limit == ends[-1]:
        json_file(run / "streams.json", streams)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, choices=(1, 2), required=True)
    p.add_argument("--arm", choices=BLOCKS, required=True)
    args = p.parse_args()
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        life(**vars(args))
