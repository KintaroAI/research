"""Tasks 00241–243. Matched predictors for deterministic shifts and direction reversal."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from correction_model import check_base
from folio_train import initial
import shared_vision
import shift_data as D
import twenty_model as M

MODES = ("Pixels", "Symbols")
STEPS = D.LENGTH-31
MEMORY = {"slow": 3000, "decay": 1000}


@torch.no_grad()
def consolidate(live, slow):
    """AdamW has just written U into live. Store S in float64 and keep W = S + F."""
    candidate = live.double()
    slow.lerp_(candidate, 1 - 2**(-1/MEMORY["slow"]))
    # U + (1 - retention) * (S - U) equals S + retention * (U - S).
    live.copy_(candidate.lerp_(slow, 1 - 2**(-1/MEMORY["decay"])))


def save_slow(folder, tick, live, slow):
    """The ordinary checkpoint remains the complete model for evaluation."""
    if slow.ndim != 1 or slow.shape != live.shape or slow.dtype != torch.float64:
        raise ValueError("Invalid slow weight layout")
    fast = live.double()-slow
    if not (torch.isfinite(slow).all() and torch.isfinite(fast).all()):
        raise ValueError("Non-finite memory")
    if tick == 0 and fast.count_nonzero().item():
        raise ValueError("Fast component must start at zero")
    with (folder/f"slow_{tick}.pt").open("xb") as file:
        torch.save(slow.cpu(), file)


class MemoryTrainer(M.Trainer):
    """Consolidate inside update so warm-up and graph replay both do it exactly once."""
    def __init__(self, codec, predictor, graph=True):
        super().__init__(codec, predictor, None, graph=graph)
        self.slow = self.bank.rows[0, 0].double()

    def update(self):
        losses = super().update()
        consolidate(self.bank.rows[0, 0], self.slow)
        return losses



class Symbols:
    """A fixed, invertible encoding of 4 × 16 character options per location."""
    def __init__(self, device):
        self.labels = torch.arange(16, device=device)
        self.font = torch.tensor(D.tiles(), device=device).reshape(16, 256).float()/255
        self.mean = self.font.mean(0)
        self.centered = self.font-self.mean

    def codes(self, ids):
        n, t, size = ids.shape
        if t % 4 or size != 16:
            raise ValueError("Expected complete clips of 16 letters per tick")
        x = (ids[..., None] == self.labels).float()
        return x.transpose(-1, -2).reshape(n, t//4, 64, 4, 4)

    @staticmethod
    def scores(z):
        return z.reshape(len(z), -1, 16, 16).transpose(-1, -2)

    def paint(self, z):
        # Leave the projection continuous for the pixel loss.
        cells = self.mean + self.scores(z) @ self.centered
        return cells.reshape(len(z), -1, 4, 4, 16, 16).transpose(3, 4).reshape(len(z), -1, 64, 64)


class SymbolTrainer(M.Trainer):
    def __init__(self, codec, predictor):
        super().__init__(codec, predictor, None)
        self.batch = self.batch.new_empty((1, 32, 16))

    def update(self):
        past = self.codec.codes(self.batch[:, :24])
        nxt = self.bank.forward(past, self.labels, self.share)
        target = self.codec.codes(self.batch[:, 24:])
        code = F.mse_loss(nxt, target)
        pixel = F.mse_loss(self.codec.paint(nxt), self.codec.paint(target).mul(255).round().div(255))
        (code+pixel).backward()
        self.bank.advance(self.labels)
        return torch.stack((code, pixel)).detach()


def inputs(mode, ids, device):
    return torch.from_numpy(D.render(ids) if mode == "Pixels" else ids).to(device)


def checkpoint(folder, tick, mode):
    state = torch.load(folder/f"{tick}.pt", weights_only=True, map_location="cpu")
    if (state["mode"] != mode or state["base_sha256"] != shared_vision.SHA256
            or state["seed"] != 1 or state["tick"] != tick
            or state["weights"].shape != (2699200,) or state["moments"].shape != (2, 2699200)
            or not torch.isfinite(state["weights"]).all() or not torch.isfinite(state["moments"]).all()
            or (state["moments"][1] < 0).any()):
        raise ValueError("Invalid snapshot")
    return state


def setup(mode, vision, parent, *, memory=False):
    if memory and (mode != "Pixels" or parent is not None):
        raise ValueError("Memory starts from a fresh pixel predictor")
    visual, predictor = initial(vision, "cuda")
    codec = visual if mode == "Pixels" else Symbols("cuda")
    if memory:
        trainer = MemoryTrainer(codec, predictor)
    else:
        trainer = M.Trainer(codec, predictor, None) if mode == "Pixels" else SymbolTrainer(codec, predictor)
    if parent is not None:
        state = checkpoint(parent/"Run", D.SAVES[-1], mode)
        if state["updates"] != 96*STEPS:
            raise ValueError("Expected a fully trained parent")
        trainer.bank.rows[0, 0].copy_(state["weights"])
        trainer.bank.rows[0, 1:].copy_(state["moments"])
        trainer.bank.steps.fill_(state["updates"])
    return visual, predictor, trainer


def parity(mode, vision, parent, *, schedule=None, memory=False):
    """Compare against per-parameter AdamW, also after restoring a nonzero clock."""
    if schedule is not None:
        schedule.check()
    visual, predictor, trainer = setup(mode, vision, parent, memory=memory)
    bank = trainer.bank
    original = {k: v.cpu() for k, v in visual.state_dict().items()}
    if memory:
        slow = M.flat(predictor.parameters()).double()
        torch.testing.assert_close(slow, trainer.slow, atol=0, rtol=0)
        torch.testing.assert_close(slow, bank.rows[0, 0].double(), atol=0, rtol=0)
    net = copy.deepcopy(predictor).requires_grad_(True)
    M.bind(bank.rows[0, 0].clone(), net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=3.e-5, weight_decay=0., capturable=True, fused=True)
    offset = 0
    for p in net.parameters():
        hi = offset+p.numel()
        opt.state[p] = dict(step=bank.steps[0].clone(), exp_avg=bank.rows[0, 1, offset:hi].clone().view_as(p),
                            exp_avg_sq=bank.rows[0, 2, offset:hi].clone().view_as(p))
        offset = hi
    width = 2 if schedule is not None and schedule.interleave else 1
    boards = ([schedule.episode(k) for k in range(width)] if schedule is not None else
              [D.episode(96 if parent is not None else 0)])
    streams = [(inputs(mode, ids, "cuda"), torch.from_numpy(D.render(ids)).cuda()) for ids in boards]
    for i in range(32):
        j, k = divmod(i, width)
        x, target_pixels = streams[k]
        batch = x[None, j:j+32]
        got = trainer.step(batch)
        if mode == "Pixels":
            got = got[2:4]
            z = visual.codes(batch[:, :24])
            targets = visual.codes(batch[:, 24:])
        else:
            hot = F.one_hot(batch.long(), num_classes=16).float()
            all_z = hot.reshape(1, 8, 4, 4, 4, 16).permute(0, 1, 2, 5, 3, 4).reshape(1, 8, 64, 4, 4)
            z, targets = all_z[:, :6], all_z[:, 6:]
        nxt = z[:, -1:]+net.ahead_block(z)
        code = (nxt-targets).square().mean()
        pixel = (trainer.codec.paint(nxt)-target_pixels[None, j+24:j+32].float()/255).square().mean()
        expected = torch.stack((code, pixel))
        torch.testing.assert_close(got, expected.detach(), atol=0, rtol=0)
        expected.sum().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if memory:
            # Independent per-parameter optimizer above. Compute the explicit fast
            # residual here instead of interpolating the live weights in place.
            with torch.no_grad():
                candidate = M.flat(net.parameters()).double()
                slow = torch.add(slow, candidate-slow, alpha=1-2**(-1/3000))
                fast = (candidate-slow)*2**(-1/1000)
                expected_live = (slow+fast).float()
                M.bind(expected_live, net.parameters())
                torch.testing.assert_close(trainer.slow, slow, atol=0, rtol=0)
                torch.testing.assert_close(bank.rows[0, 0], expected_live, atol=0, rtol=0)
                for row, key in enumerate(("exp_avg", "exp_avg_sq"), 1):
                    ref = M.flat(opt.state[p][key] for p in net.parameters())
                    torch.testing.assert_close(bank.rows[0, row], ref, atol=0, rtol=0)
                clocks = torch.stack([opt.state[p]["step"] for p in net.parameters()])
                if trainer.count != i+1 or bank.steps.item() != i+1 or not (clocks == i+1).all():
                    raise ValueError("Memory update clock mismatch")
                if (trainer.capture is not None) != (i >= 5):
                    raise ValueError("Unexpected graph capture boundary")
                reference = z[:, -1:]+net.ahead_block(z)
                actual = bank.forward(z, trainer.labels, trainer.share)
                torch.testing.assert_close(actual, reference, atol=0, rtol=0)
                torch.testing.assert_close(visual.paint(actual), visual.paint(reference), atol=0, rtol=0)
    check_base(visual, original)
    torch.testing.assert_close(bank.rows[0, 0], M.flat(net.parameters()), atol=0, rtol=0)
    for j, key in enumerate(("exp_avg", "exp_avg_sq"), 1):
        exp = M.flat(opt.state[p][key] for p in net.parameters())
        torch.testing.assert_close(bank.rows[0, j], exp, atol=0, rtol=0)
    if any(opt.state[p]["step"] != bank.steps[0] for p in net.parameters()):
        raise ValueError("Optimizer clock mismatch")
    if memory:
        print("Matched 32 independent updates including slow and live weights, moments, clocks, "
              "losses and forecasts across graph capture", mode, flush=True)
    else:
        print("Matched 32 independent updates including weights and moments", mode, flush=True)


def train(out, mode, vision, parent, *, schedule=None, memory=False):
    if schedule is None:
        D.disjoint()
    else:
        if parent is not None or mode != "Pixels":
            raise ValueError("Scheduled runs require a fresh pixel model")
        schedule.check()
    folder = out/"Run"
    folder.mkdir(parents=True, exist_ok=False)
    visual, _, trainer = setup(mode, vision, parent, memory=memory)
    original = {k: v.cpu() for k, v in visual.state_dict().items()}
    bank = trainer.bank
    prior = int(bank.steps.item())
    offset = 96 if parent is not None else 0
    saves = D.RETURN if offset else D.SAVES
    info = dict(seed=1, mode=mode, base_sha256=shared_vision.SHA256, prior_updates=prior,
                initial_sha256=hashlib.sha256(bank.rows[0, 0].cpu().numpy()).hexdigest(),
                saves=saves, tests=["right", "left"] if offset else ["right"], lr=M.LR,
                model=visual.cfg, device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                cuda=torch.version.cuda)
    if schedule is not None:
        saves = schedule.saves
        info.update(saves=saves, directions=schedule.directions, name=schedule.name, tests=["right", "left"])
    width = 2 if schedule is not None and schedule.interleave else 1
    if width == 2:
        info["interleave"] = True
    if memory:
        info["memory"] = MEMORY
    (folder/"info.json").write_text(json.dumps(info, indent=2)+"\n")
    horizon = saves[-1]
    n = horizon//D.LENGTH
    starts = np.arange(horizon)
    starts = starts[starts % D.LENGTH < STEPS]
    if width == 2:
        starts = starts.reshape(-1, width, STEPS).transpose(0, 2, 1).reshape(-1)
    losses = bank.rows.new_empty((len(starts), 2))
    hashes = np.empty((n, 32), np.uint8)
    digest = hashlib.sha256()

    def save(tick):
        check_base(visual, original)
        updates = prior+trainer.count
        if trainer.count != tick//D.LENGTH*STEPS or bank.steps.item() != updates:
            raise ValueError("Updates lost")
        if not torch.isfinite(bank.rows).all() or not torch.isfinite(losses[:trainer.count]).all():
            raise ValueError("Non-finite training")
        if memory:
            save_slow(folder, tick, bank.rows[0, 0], trainer.slow)
        with (folder/f"{tick}.pt").open("xb") as file:
            torch.save(dict(mode=mode, seed=1, base_sha256=shared_vision.SHA256, tick=tick, updates=updates,
                            input_sha256=digest.hexdigest(), weights=bank.rows[0, 0].cpu(),
                            moments=bank.rows[0, 1:].cpu()), file)

    save(0)
    start = time.monotonic()
    for first in range(0, n, width):
        streams = []
        for e in range(first, first+width):
            ids = D.episode(offset+e) if schedule is None else schedule.episode(e)
            hashes[e] = np.frombuffer(hashlib.sha256(ids).digest(), np.uint8)
            digest.update(ids)
            streams.append(inputs(mode, ids, "cuda"))
        # Each stream contributes its newest 32-frame window exactly once.
        for j in range(STEPS):
            for k, frames in enumerate(streams):
                i = trainer.count
                if starts[i] != (first+k)*D.LENGTH+j:
                    raise ValueError("Unexpected training window")
                row = trainer.step(frames[None, j:j+32])
                losses[i].copy_(row[2:4] if mode == "Pixels" else row)
        tick = (first+width)*D.LENGTH
        if tick in saves:
            save(tick)
        if tick % 1000 == 0:
            torch.cuda.synchronize()
            print(mode, tick, prior+trainer.count, round(time.monotonic()-start, 2), "seconds", flush=True)
    np.savez(folder/"training.npz", starts=starts, losses=losses.cpu().numpy(), sha256=hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("vision", "out", "parent"):
        parser.add_argument("--"+name, type=Path, required=name != "parent")
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--parity", action="store_true")
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.parity:
            parity(args.mode, args.vision, args.parent)
        else:
            train(args.out, args.mode, args.vision, args.parent)
