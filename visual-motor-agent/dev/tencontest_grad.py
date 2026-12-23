"""Task 00406. Reproduce 6k from seed and audit sampled updates with ordinary AdamW."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

import tencontest as train
from tencontest_check import FULL, MODELS, require, stream


PREFIX = 6000
SPAN = 96


def exact(actual, expected, label):
    if not torch.equal(actual, expected) or actual.dtype != expected.dtype:
        torch.testing.assert_close(actual, expected, atol=0, rtol=0, msg=lambda s: f"{label}: {s}")


class Ordinary:
    """One network per identity and one AdamW state per parameter, without row swapping."""
    def __init__(self, pair):
        self.codec = pair.codec
        self.nets, self.opts = [], []
        for row, clock in zip(pair.bank.rows, pair.bank.steps, strict=True):
            net = copy.deepcopy(pair.readers[0]).requires_grad_(True)
            vector_to_parameters(row[0].clone(), net.parameters())
            opt = torch.optim.AdamW(net.parameters(), lr=3e-5, weight_decay=0.,
                                    fused=row.is_cuda, capturable=row.is_cuda)
            chunks = row[1:].clone().split([p.numel() for p in net.parameters()], dim=1)
            for p, (mean, square) in zip(net.parameters(), chunks, strict=True):
                opt.state[p] = dict(step=clock.clone(), exp_avg=mean.view_as(p),
                                    exp_avg_sq=square.view_as(p))
            self.nets.append(net)
            self.opts.append(opt)

    def ahead(self, history, ids):
        z = self.codec.codes(history)
        return torch.cat([z[:, -1:] + self.nets[i].ahead_block(z) for i in ids])

    @torch.no_grad()
    def issue(self, history, ids):
        # Match the frozen readers' attention dispatch as well as no_grad.
        for i in ids:
            self.nets[i].requires_grad_(False)
        try:
            return self.codec.paint(self.ahead(history, ids))
        finally:
            for i in ids:
                self.nets[i].requires_grad_(True)

    def step(self, window, writers):
        target = window[:, 24:]
        future = self.ahead(window[:, :24], writers)
        latent = (future-self.codec.codes(target)).square().flatten(1).mean(1)
        pixel = (self.codec.paint(future)-target.float()/255).square().flatten(1).mean(1)
        (latent+pixel).sum().backward()
        for i in writers:
            self.opts[i].step()
            self.opts[i].zero_grad(set_to_none=True)
        return torch.stack((latent.detach(), pixel.detach()), dim=1)

    @torch.no_grad()
    def compare(self, bank, tick):
        for i, (net, opt) in enumerate(zip(self.nets, self.opts, strict=True)):
            name = f"Model {i+1} at tick {tick}"
            exact(parameters_to_vector(net.parameters()), bank.rows[i, 0], name+" weights")
            state = [opt.state[p] for p in net.parameters()]
            for k, field in enumerate(("exp_avg", "exp_avg_sq"), 1):
                exact(parameters_to_vector(s[field] for s in state), bank.rows[i, k], name+" "+field)
            clocks = torch.stack([s["step"] for s in state])
            exact(clocks, bank.steps[i].expand_as(clocks), name+" clocks")


@torch.no_grad()
def snapshot(folder, tick, bank, restore=False):
    """Compare seed and 6k with the actual files. Reload later full states for short audits."""
    data = json.loads((folder/f"state_{tick}.json").read_text())
    require(data["moments"] is not None and len(data["steps"]) == MODELS, "Expected full snapshot")
    for kind, rows in (("weights", bank.rows[:, 0]), ("moments", bank.rows[:, 1:])):
        for key, row in zip(data[kind], rows, strict=True):
            value = np.load(folder/kind/(key+".npy"), allow_pickle=False)
            require(value.shape == row.shape and value.dtype == np.float32
                    and hashlib.sha256(value).hexdigest() == key, f"Bad {kind} at {tick}")
            if restore:
                row.copy_(torch.from_numpy(value))
            else:
                require(hashlib.sha256(row.contiguous().cpu().numpy()).hexdigest() == key,
                        f"Reproduced {kind} differ at {tick} from {key}")
    clocks = bank.steps.new_tensor(data["steps"])
    if restore:
        bank.steps.copy_(clocks)
    else:
        exact(bank.steps, clocks, f"Clocks at {tick}")
    return data["active"]


def opening(pair, frames, folder):
    route = train.Contest()
    prediction = pair.calibrate(frames[None, :24])
    scores = train.errors(prediction, frames[None, 24:32])
    route.start(scores)
    with np.load(folder/"calibration.npz", allow_pickle=False) as log:
        np.testing.assert_array_equal(prediction.cpu().numpy(), log["pixels"], strict=True)
        np.testing.assert_array_equal(scores, log["errors"], strict=True)
        require(route.active == log["active"].tolist(), "Different opening pair")
    return route


def recordings(folder):
    with np.load(folder/"training.npz", allow_pickle=False) as f:
        log = dict(f)
    with np.load(folder/"samples.npz", allow_pickle=False) as f:
        log["samples"] = dict(zip(f["indices"].tolist(), f["pixels"], strict=True))
    require(set(log["samples"]) == set(train.sampled(train.ORIGINS)), "Missing recorded trios")
    return log


def segment(pair, route, tape, start, stop, log):
    """Run a full prefix visit or the first 96 ticks after a later full checkpoint.

    `tape` begins 31 frames before the boundary where possible. The prefix uses
    its own uninterrupted challenger RNG. Later windows use the archived trial ID
    because the shuffle queue isn't in a checkpoint. Always recompute admission.
    """
    first, offset = max(32, start+1), max(0, start-31)
    direct = Ordinary(pair)
    pair.activate(route.active)
    losses, writers = [], []
    pending = None
    contests = admissions = sampled = 0
    for t in range(first, stop+1):
        end = t-offset
        if t >= 40 and t % 16 == 8:
            j = (t-40)//16
            require(pending is None, "Overlapping forecasts")
            ids = (route.entrants() if start < PREFIX
                   else [*route.active, int(log["ids"][j, 2])])
            observed = tape[None, end-24:end]
            pending = pair.issue(observed, ids)
            if direct is not None:
                alternate = direct.issue(observed, ids)
                if not torch.equal(alternate, pending):
                    direct.compare(pair.bank, t-1)
                    exact(alternate, pending, f"Ordinary forecast at {t}, IDs {ids}")
            if log is not None:
                require(log["origin"][j] == t and log["ids"][j].tolist() == ids,
                        f"Wrong contest at {t}")
                if j in log["samples"]:
                    image = (pending*255).round().clamp(0, 255).byte().cpu().numpy()
                    np.testing.assert_array_equal(image, log["samples"][j], strict=True,
                                                  err_msg=f"Recorded trio at {t}")
                    sampled += 1
        writers.append(route.active.copy())
        window = tape[None, end-32:end]
        # Graph replay reuses the same loss storage on the next update.
        current = pair.step(window).clone()
        losses.append(current)
        if direct is not None:
            exact(direct.step(window, route.active), current, f"Ordinary loss at {t}")
            if t == start+SPAN:
                direct.compare(pair.bank, t)
                direct = None
        if t >= 48 and t % 16 == 0:
            require(pending is not None and 48+16*j == t, f"Missing issue at {t-8}")
            avg = (pending[:1]+pending[1:2])*.5
            actual = tape[None, end-8:end].float()/255
            scores = (torch.cat((pending, avg))-actual).square().mean((1, 2, 3)).cpu().numpy()
            route.decide(ids, scores[:3])
            if log is not None:
                np.testing.assert_array_equal(scores[:3], log["errors"][j], strict=True,
                                              err_msg=f"Recorded costs at {t}")
                require(scores[3] == log["mean"][j] and route.active == log["after"][j].tolist(),
                        f"Wrong ensemble cost or verdict at {t}")
            pair.activate(route.active)
            contests += 1
            admissions += int(ids[2] in route.active)
            pending = None
    require(pending is None and direct is None, "Incomplete audit interval")
    if log is not None:
        part = slice(first-32, stop-31)
        np.testing.assert_array_equal(np.asarray(writers, np.uint8), log["writes"][part], strict=True)
        np.testing.assert_array_equal(torch.stack(losses).cpu().numpy(), log["losses"][part],
                                      strict=True, err_msg=f"Recorded losses at {first}–{stop}")
    print(f"Ticks {first}–{stop}: {len(writers)*2} updates, {contests} trios, {admissions} admissions,"
          f" {sampled} archived trios, ordinary AdamW through {start+SPAN}", flush=True)
    return contests, admissions


def verify(out, vision, prefix=False):
    frames = stream(out)
    folder = out/"Cold"
    log = None if prefix else recordings(folder)
    pair = train.initialize(vision)
    frozen = {k: x.cpu().clone() for k, x in pair.codec.state_dict().items()}
    require(snapshot(folder, 0, pair.bank) == [], "Pair was assigned before calibration")
    first = torch.from_numpy(frames[:PREFIX].copy()).cuda()
    route = opening(pair, first, folder)
    done = 0
    with (folder/"progress.jsonl").open() as progress:
        for t in range(0, PREFIX, 2000):
            n, admissions = segment(pair, route, first[max(0, t-31):t+2000], t, t+2000, log)
            done += n
            expected = dict(tick=t+2000, steps=pair.bank.steps.long().tolist(), active=route.active,
                            contests=done, admits=admissions)
            require(json.loads(next(progress)) == expected, f"Progress differs at {t+2000}")
    require(pair.count == PREFIX-31 and snapshot(folder, PREFIX, pair.bank) == route.active,
            "Wrong 6k boundary")
    print("Matched initial and 6k weights, both AdamW moments, clocks and active pair", flush=True)
    if not prefix:
        for t in FULL[1:-1]:
            route = train.Contest()
            route.active = snapshot(folder, t, pair.bank, restore=True)
            tape = torch.from_numpy(frames[t-31:t+SPAN].copy()).cuda()
            segment(pair, route, tape, t, t+SPAN, log)
    train.check_base(pair.codec, frozen)
    print("Verified frozen vision and", "prefix" if prefix else "prefix and later samples", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vision", type=Path, required=True)
    parser.add_argument("--prefix", action="store_true",
                        help="Reproduce the 6k state while training is still running")
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        verify(**vars(parser.parse_args()))
