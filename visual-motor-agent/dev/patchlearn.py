"""Task 00411. Compare ordinary updates to training weighted by recent patch wins."""
import copy
import hashlib
import json
import time

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

from correction_model import check_base
from folio_check import require
import motiontime as M
from twenty_model import Bank, Trainer

ARMS = ("Uniform", "Local")
IDS = (8, 10)


def patch_error(error):
    """Reduce eight squared-error images into an 8 x 8 grid of mean errors."""
    return error.reshape(-1, 8, 8, 8, 8, 8).mean((1, 3, 5))


@torch.no_grad()
def allocation(a, b):
    """Output a normalized map per model and the underlying T8 minus T10 wins."""
    win = torch.sign(patch_error(b)-patch_error(a))
    raw = torch.cat((1+.5*win, 1-.5*win))
    return raw/raw.mean((1, 2), keepdim=True), win


def weighted(code, pixels, mask):
    """Mean over real pixels and all latent entries. Both maps have mean one."""
    small = mask.reshape(4, 2, 4, 2).mean((1, 3))
    large = mask.repeat_interleave(8, 0).repeat_interleave(8, 1)
    return (code*small).mean() + (pixels*large).mean()


class Pair(Trainer):
    """Use two independent one-model banks. Only the loss maps are coupled."""
    def __init__(self, codec, predictors, arm):
        super().__init__(codec, predictors[0], None)
        self.banks = (self.bank, Bank(predictors[1], 1, 1))
        require(arm in ARMS, "Unknown loss")
        self.local = arm == "Local"

    def update(self):
        z = self.codec.codes(self.batch[:, :24])
        target = self.batch[:, 24:]
        future = [b.forward(z, self.labels, self.share) for b in self.banks]
        codes = self.codec.codes(target)
        observed = target.float()/255.
        pixels = [(self.codec.paint(f)-observed).square() for f in future]
        masks, win = allocation(*pixels)
        losses = []
        for b, guess, pic, mask in zip(self.banks, future, pixels, masks, strict=True):
            err = (guess-codes).square()
            loss = weighted(err, pic, mask) if self.local else err.mean()+pic.mean()
            loss.backward()
            b.advance(self.labels)
            losses.append(loss.detach())
        return torch.stack((*losses, (win > 0).sum(), (win < 0).sum(), (win == 0).sum()))


def parity(codec, predictors, frames, arm):
    """Check a graph replay and both optimizer clocks against conventional updates."""
    model = Pair(codec, predictors, arm)
    nets = [copy.deepcopy(net).requires_grad_(True) for net in predictors]
    opts = [torch.optim.AdamW(net.parameters(), lr=3e-5, weight_decay=0.,
                              capturable=True, fused=True) for net in nets]
    for step in range(12):
        x = frames[:1, step:step+32]
        actual = model.step(x)
        z = codec.codes(x[:, :24])
        goal = codec.codes(x[:, 24:])
        pred = [z[:, -1:]+net.ahead_block(z) for net in nets]
        px = [(codec.paint(y)-x[:, 24:].float()/255.).square() for y in pred]
        a, b = [e.detach().view(1, 8, 8, 8, 8, 8).mean((1, 3, 5)) for e in px]
        wins = torch.stack([(a < b).sum(), (b < a).sum(), (a == b).sum()])
        torch.testing.assert_close(wins.float(), actual[2:], rtol=0, atol=0)
        for j, opt in enumerate(opts):
            code = (pred[j]-goal).square()
            if arm == "Local":
                diff = (a-b if j else b-a).squeeze(0)
                m = torch.where(diff > 0, 1.5, torch.where(diff < 0, .5, 1.))
                m /= m[None].mean((1, 2))[0]
                site = m.unflatten(1, (4, 2)).unflatten(0, (4, 2)).mean((1, 3))
                image = m[:, None, :, None].expand(8, 8, 8, 8).reshape(64, 64)
                loss = (code*site).mean()+(px[j]*image).mean()
            else:
                loss = code.mean()+px[j].mean()
            torch.testing.assert_close(loss.detach(), actual[j], rtol=0, atol=0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    for net, opt, bank in zip(nets, opts, model.banks, strict=True):
        reference = [parameters_to_vector(net.parameters())]
        for k in ("exp_avg", "exp_avg_sq"):
            reference.append(parameters_to_vector(opt.state[p][k] for p in net.parameters()))
        torch.testing.assert_close(bank.rows[0], torch.stack(reference).detach(), rtol=0, atol=0)
        require(bank.steps.item() == 12 == model.count, "Wrong clocks")
    print("Verified 12 paired updates and moments", arm, flush=True)


def run(out, vision, bank):
    seeds = [M.parent(bank, number) for number in IDS]
    for world in M.PARENTS:
        frames, meta = M.tape(world)
        movie = torch.from_numpy(frames).cuda()
        folder = out/world
        folder.mkdir(parents=True, exist_ok=False)
        (folder/"inputs.json").write_text(json.dumps(meta, indent=2)+"\n")
        for arm in ARMS:
            dest = folder/arm
            dest.mkdir()
            (codec, first), (_, second) = [M.start(vision, v, 4) for key, v, ref in seeds]
            predictors = (first, second)
            frozen = {k: x.cpu().clone() for k, x in codec.state_dict().items()}
            parity(codec, predictors, movie, arm)
            tr = Pair(codec, predictors, arm)
            trace = torch.empty((M.updates(M.TICKS[-1]), 5), device="cuda")
            info = dict(world=world, arm=arm, parents=[s[0] for s in seeds], frames=meta["sha256"],
                        ticks=M.TICKS, device=torch.cuda.get_device_name(),
                        torch=str(torch.__version__), cuda=torch.version.cuda, saves={})
            before = time.monotonic()
            for tick in range(M.VISITS*M.LENGTH+1):
                if tick in M.TICKS:
                    check_base(codec, frozen)
                    require(all(b.steps.item() == tr.count == M.updates(tick) for b in tr.banks),
                            "Bad clock")
                    rows = np.stack([b.rows[0].detach().cpu().numpy() for b in tr.banks])
                    require(np.isfinite(rows).all() and (rows[:, 2] >= 0).all(), "Invalid optimizer")
                    np.save(dest/f"weights_{tick}.npy", rows[:, 0])
                    if tick == M.TICKS[-1]:
                        np.save(dest/"moments.npy", rows[:, 1:])
                    seconds = time.monotonic()-before
                    info["saves"][tick] = dict(steps=tr.count, seconds=seconds,
                                               sha256=[hashlib.sha256(v).hexdigest()
                                                       for v in rows[:, 0]])
                    print(world, arm, tick, tr.count, round(seconds, 2), flush=True)
                i, j = divmod(tick, M.LENGTH)
                if j >= M.OFFSET:
                    index = tr.count
                    trace[index].copy_(tr.step(movie[i:i+1, j-M.OFFSET:j+1]))
            require(torch.isfinite(trace).all() and (trace[:, 2:].sum(1) == 64).all(),
                    "Bad winner counts")
            np.save(dest/"training.npy", trace.cpu().numpy())
            (dest/"info.json").write_text(json.dumps(info, indent=2)+"\n")


if __name__ == "__main__":
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(**vars(M.arguments()))
