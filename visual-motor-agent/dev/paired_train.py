"""Task 467. One shared predictor, two history endings and one update per movement."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

from correction_model import check_base
import eight
from pairedbase import initial, VISION
from pair_stream import generate, render
from priming_audit import require
from salience import Trainer, WIDTH, save_npy
from stream_live import save

MOVES = 500000
TICKS = (0, 25000, 50000, 100000, 250000, MOVES)
WARM = 16
SEED = 46701
INTERVENTION = .2
FIRST_WEIGHT = 4
REPLAY = (WARM+500, MOVES-500)
AUDIT = (17, 18, 21, 22, *REPLAY, *TICKS[1:])


def valid_targets(explore, hit):
    """Two forecasts starting at frame 2*p and 2*p+1 for each decision p.

    Never imitate a sampled action or try to predict the random scene after a hit.
    If the sampled action is already in the history, its consequence is supervised.
    """
    cut = np.stack((explore, hit), axis=1).reshape(-1)
    # The final target of the later window is the command on movement p+4.
    windows = np.lib.stride_tricks.sliding_window_view(cut[24:], 9)[::2]
    masks = np.stack((windows[:, :8], windows[:, 1:]), axis=1)
    return np.logical_and.accumulate(~masks, axis=-1)


def objective(forecast, target, valid, codec):
    """No code target may straddle the boundary of a supervised prefix."""
    difference = (forecast-codec.codes(target)).square().mean((2, 3, 4))
    full = valid.reshape(2, 2, 4).all(-1)
    code = (difference*full).sum()/full.sum().clamp_min(1)
    residual = (codec.paint(forecast)-target.float()/255).square().mean((2, 3))
    scale = valid.float()
    scale[:, 0] *= FIRST_WEIGHT
    pixel = (residual*scale).sum()/scale.sum().clamp_min(1)
    return code, pixel


class Paired(Trainer):
    def __init__(self, codec, net, weights):
        super().__init__(codec, net, weights, 'Dense', lr=eight.RATE['demo'], k=WIDTH)
        self.batch = torch.empty((33, 64, 64), dtype=torch.uint8, device=weights.device)
        self.valid = torch.empty((2, 8), dtype=torch.bool, device=weights.device)
        self.dense = torch.ones_like(weights, dtype=torch.bool)

    def update(self):
        clips = torch.stack((self.batch[:32], self.batch[1:]))
        history = self.codec.codes(clips[:, :24])
        prediction = history[:, -1:]+self.net.ahead_block(history)
        code, pixel = objective(prediction, clips[:, 24:], self.valid, self.codec)
        (code+pixel).backward()
        gradient = torch.cat([p.grad.flatten() for p in self.net.parameters()])
        self.net.zero_grad(set_to_none=True)
        self.opt.advance(gradient, self.dense)
        return torch.stack((code.detach(), pixel.detach()))

    def pair(self, film, valid):
        self.valid.copy_(valid)
        return self.step(film)


def learner(vision, state=None):
    codec, net = initial(vision, 'cuda')
    weights = parameters_to_vector(net.parameters()).detach()
    if state is not None:
        weights.copy_(torch.from_numpy(state["weights"]))
    model = Paired(codec, net, weights)
    if state is not None:
        for key in ("m", "v"):
            getattr(model.opt, key).copy_(torch.from_numpy(state[key]))
        model.opt.steps.fill_(int(state['steps']))
        model.opt.mask.fill_(True)
    return model


def state_at(model, t):
    opt = model.opt
    age = max(0, t-WARM)
    require((opt.steps == age).all() and (opt.mask.all() if age else not opt.mask.any()), 'Adam clock')
    data = {k: getattr(opt, k).cpu().numpy() for k in ('weights', 'm', 'v')}
    require(all(np.isfinite(v).all() for v in data.values()), 'Invalid optimizer state')
    return dict(**data, steps=np.int64(age))


def snapshot(model, folder, t):
    state = state_at(model, t)
    if t in (*REPLAY, MOVES):
        np.savez(folder/'optimizer'/f'{t}.npz', **state)
    if t in TICKS:
        save_npy(folder/'weights'/f'{t}.npy', state['weights'])


def train(out, vision):
    folder = out/'demo'
    (folder/'weights').mkdir(parents=True)
    (folder/'optimizer').mkdir()
    model = learner(vision)
    original = {k: v.detach().cpu().clone() for k, v in model.codec.state_dict().items()}
    snapshot(model, folder, 0)
    data = generate(MOVES, SEED, INTERVENTION)
    valid = valid_targets(data['explore'], data['hit'])
    require(valid.shape == (MOVES-WARM, 2, 8) and valid[:, :, 0].any(1).all(), 'No supervised target')
    save(folder/'stream.npz', data)
    save(folder/'masks.npz', dict(valid=valid))
    video = render(data)
    print("Movements", MOVES, "exploration", data['explore'].sum(), "successful clicks", data['hit'].sum(),
          "first frames supervised", valid[:, :, 0].sum(0), flush=True)
    cfg = dict(movements=MOVES, lr=model.opt.lr, vision=VISION, original=eight.RANDOM, seed=SEED,
               explore=INTERVENTION, first=FIRST_WEIGHT, video=hashlib.sha256(video).hexdigest(),
               params=WIDTH, device=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda)
    (folder/'config.json').write_text(json.dumps(cfg, indent=2)+'\n')
    film, mask = torch.from_numpy(video).cuda(), torch.from_numpy(valid).cuda()
    losses = torch.empty((len(valid), 2), device='cuda')
    windows = {}
    start = time.monotonic()
    for j in range(len(valid)):
        # At movement j+17, both windows are available. Never use its result before it exists.
        t = j+1+WARM
        losses[j].copy_(model.pair(film[2*j:2*j+33], mask[j]))
        if t in AUDIT:
            windows[t] = model.batch.cpu().numpy()
        if t in TICKS or t in REPLAY:
            snapshot(model, folder, t)
        if t % 5000 == 0 or t in REPLAY:
            recent = losses[j-499:j+1].mean(0).tolist()
            require(np.isfinite(recent).all(), 'Nonfinite objective')
            print(t, 'updates', model.count, 'losses', *recent, 'seconds', round(time.monotonic()-start, 2),
                  flush=True)
    require(model.count == MOVES-WARM and torch.isfinite(losses).all(), 'Missing updates')
    check_base(model.codec, original)
    np.save(folder/'losses.npy', losses.cpu().numpy(), allow_pickle=False)
    save(folder/'audit.npz', dict(ticks=np.array(sorted(windows)), windows=np.stack([windows[t] for t in sorted(windows)])))
    print('Unchanged vision. Finished updates', model.count, flush=True)


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'vision'):
        args.add_argument('--'+name, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(args.parse_args()))
