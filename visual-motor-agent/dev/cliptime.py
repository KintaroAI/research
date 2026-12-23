"""Task 00407. Same six observed grids and eight real future frames, variable output packing."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from correction_model import check_base
import cross_data
from folio_check import require
from folio_train import initial
from tencontest_inputs import check_pages
from twenty_model import Trainer

T4 = "7cf99dada5b3710d5f830e438f7f3285ae95b94f61e110047e2e0abd6fe5a910"
GROUPS = (4, 2, 1)
TICKS = (0, 500, 3000, 6000, 9000, 12000, 15000, 18000, 21000, 24000)
STEPS = 469


def stream():
    # Check all cyclic rotations against the million-tick stream and the open exam.
    numbers = [*range(10000, 10664), *range(20000, 20048)]
    pages = np.stack([cross_data.grid("A", i) for i in numbers])
    check_pages(pages, cross_data.exam("A")["history"][0, :, -1])
    ids = np.stack([cross_data.episode("A", i) for i in numbers[-48:]])
    return cross_data.render(ids)


def expand(x, group):
    require(group in GROUPS and x.shape[1] == 8, "Expected an eight-frame target")
    return x if group == 4 else x.repeat_interleave(4//group, dim=1)


def collect(x, group):
    require(group in GROUPS and x.shape[1] == 32//group, "Wrong decoded length")
    return x if group == 4 else x.unflatten(1, (8, 4//group)).mean(2)


@torch.no_grad()
def positions(net, group):
    """Preserve the center of each original future position, separating identical copies."""
    require(net.block == 2 and net.window == 8 and group in GROUPS, "Wrong architecture")
    if group == 4:
        return
    v = net.when
    copies = 4//group
    phase = ((torch.arange(copies, device=v.device)+.5)/copies-.5)*.2
    future = (v[6:, None]+phase[None, :, None, None]*(v[7]-v[6])).flatten(0, 1)
    net.when = torch.nn.Parameter(torch.cat((v[:6], future)), requires_grad=False)
    net.window, net.block = 6+2*copies, 2*copies
    # ahead_block constructs its own mask. Keep the nonpersistent forward mask consistent.
    clock = torch.arange(net.window, device=v.device).repeat_interleave(net.tokens)
    net.mask = clock[None, :] <= clock[:, None]


def start(vision, bank, group, device="cuda"):
    codec, net = initial(vision, device)
    w = np.load(bank/"Cold"/"weights"/(T4+".npy"), allow_pickle=False)
    require(w.shape == (2699200,) and w.dtype == np.float32 and hashlib.sha256(w).hexdigest() == T4,
            "Expected vm-00391 T4 at one million ticks")
    vector_to_parameters(torch.from_numpy(w).to(device), net.parameters())
    positions(net, group)
    return codec, net


class Fit(Trainer):
    def __init__(self, codec, net, group):
        super().__init__(codec, net, None)
        self.group = group

    def update(self):
        z = self.codec.codes(self.batch[:, :24])
        target = expand(self.batch[:, 24:], self.group)
        guess = self.bank.forward(z, self.labels, self.share)
        code = (guess-self.codec.codes(target)).square().mean()
        pixel = (self.codec.paint(guess)-target.float()/255).square().mean()
        (code+pixel).backward()
        self.bank.advance(self.labels)
        return torch.stack((code, pixel)).detach()


def parity(codec, net, group, frames):
    """Warm-up and graph replay checked against an ordinary optimizer per parameter."""
    f = Fit(codec, net, group)
    other = copy.deepcopy(net).requires_grad_(True)
    opt = torch.optim.AdamW(other.parameters(), lr=3e-5, weight_decay=0, fused=True, capturable=True)
    for j in range(24):
        x = frames[:1, j:j+32]
        actual = f.step(x)
        z = codec.codes(x[:, :24])
        target = x[:, 24:, None].expand(-1, -1, 4//group, -1, -1).flatten(1, 2)
        pred = z[:, -1:]+other.ahead_block(z)
        losses = torch.stack(((pred-codec.codes(target)).square().mean(),
                              (codec.paint(pred)-target.float()/255.).square().mean()))
        torch.testing.assert_close(actual, losses.detach(), rtol=0, atol=0)
        opt.zero_grad(set_to_none=True)
        losses.sum().backward()
        opt.step()
    rows = f.bank.rows[0]
    expect = [parameters_to_vector(other.parameters())]
    for k in ("exp_avg", "exp_avg_sq"):
        expect.append(parameters_to_vector(opt.state[p][k] for p in other.parameters()))
    torch.testing.assert_close(rows, torch.stack(expect).detach(), rtol=0, atol=0)
    require(f.bank.steps.item() == 24 and all(opt.state[p]["step"].item() == 24
                                             for p in other.parameters()), "Bad parity clocks")
    print("Verified 24 updates, moments and clocks", group, flush=True)


def train(out, bank, vision):
    video = stream()
    movie = torch.from_numpy(video).cuda()
    for group in GROUPS:
        folder = out/f"g{group}"
        folder.mkdir(parents=True, exist_ok=False)
        codec, net = start(vision, bank, group)
        fixed = {k: x.cpu().clone() for k, x in codec.state_dict().items()}
        parity(codec, net, group, movie)
        tr = Fit(codec, net, group)
        del net
        losses = torch.empty((48, STEPS, 2), device="cuda")
        info = dict(parent=T4, group=group, predictor=tr.bank.rows.shape[-1],
                    ticks=TICKS, frames=hashlib.sha256(video).hexdigest(),
                    device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                    cuda=torch.version.cuda, lr=3e-5)
        (folder/"info.json").write_text(json.dumps(info, indent=2)+"\n")
        before = time.monotonic()
        for i in range(49):
            tick = i*500
            if tick in TICKS:
                check_base(codec, fixed)
                require(tr.bank.steps.item() == tr.count == i*STEPS, "Wrong update count")
                rows = tr.bank.rows[0].detach().cpu().numpy()
                require(np.isfinite(rows).all() and (rows[2] >= 0).all(), "Invalid AdamW")
                np.save(folder/f"weights_{tick}.npy", rows[0])
                if tick == TICKS[-1]:
                    np.save(folder/"moments.npy", rows[1:])
                print(group, tick, tr.count, "seconds", round(time.monotonic()-before, 2), flush=True)
            if i == 48:
                break
            for j in range(STEPS):
                losses[i, j].copy_(tr.step(movie[i:i+1, j:j+32]))
        require(torch.isfinite(losses).all().item(), "Nonfinite losses")
        np.save(folder/"losses.npy", losses.cpu().numpy())


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "bank"):
        parser.add_argument("--"+name, type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(arguments()))
