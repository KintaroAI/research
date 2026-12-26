"""Task 466. Adapt vm444 Moving to two temporal positions of paired commands."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import eight
from pair_stream import generate, render
from passdepth import Training
from priming_audit import require
from stream_live import save

WORLD, PLAN, FIRST, STEPS, MOVES, BATCH = 46601, 46603, 46604, 20000, 500000, 48
AUDIT = (1, 5, 6, 500, 5000, STEPS)


def plan():
    rng = np.random.default_rng(PLAN)
    index = rng.integers(MOVES-2, size=(STEPS, BATCH))*2
    index[:, BATCH//2:] += 1
    sigma = rng.integers(26, size=index.shape, dtype=np.uint8)
    return dict(index=index, sigma=sigma)


def train(out, vision):
    out.mkdir(parents=True, exist_ok=True)
    schedule = plan()
    data = generate(MOVES, WORLD, .4)
    save(out/'stream.npz', data)
    save(out/'plan.npz', schedule)
    print("Data ready", int(data['explore'].sum()), "exploration steps",
          int(data['hit'].sum()), "resets", flush=True)
    frames = render(data)
    film = torch.from_numpy(frames).cuda()
    codec, _ = eight.initial(vision, 'cuda')
    model = Training(codec, True, 'Noisy')
    model.decay()  # fresh AdamW, set 1e-4 before the first update and graph capture
    config = dict(initial=eight.VISION, setup='Noisy', seed=WORLD, plan=PLAN, noise=FIRST,
                  steps=STEPS, lr=model.opt.param_groups[0]['lr'], batch=BATCH, moves=MOVES,
                  video=hashlib.sha256(frames).hexdigest(), device=torch.cuda.get_device_name(),
                  torch=torch.__version__, cuda=torch.version.cuda)
    (out/'config.json').write_text(json.dumps(config, indent=2)+'\n')
    generator = torch.Generator(device='cuda').manual_seed(FIRST)
    indices = torch.from_numpy(schedule['index']).cuda()[..., None]+torch.arange(4, device='cuda')
    sigma = torch.from_numpy(schedule['sigma']).cuda()
    terms = torch.empty((STEPS, 2), device='cuda')
    audit = []
    start = time.monotonic()
    for i in range(STEPS):
        target = film.index_select(0, indices[i].flatten()).reshape(BATCH, 4, 64, 64)
        noise = torch.randn(target.shape, device='cuda', generator=generator)
        inputs = noise.mul_(sigma[i, :, None, None, None]).add_(target).round_().clamp_(0, 255).byte()
        terms[i].copy_(model.step(inputs, target))
        if i+1 in AUDIT:
            audit.append((inputs.cpu().numpy(), target.cpu().numpy()))
        if (i+1) % 1000 == 0 or i+1 in AUDIT:
            print(i+1, 'losses', terms[max(0, i-499):i+1].mean(0).tolist(), 'seconds',
                  round(time.monotonic()-start, 2), flush=True)
    require(model.index == STEPS and torch.isfinite(terms).all(), 'Incomplete training')
    save(out/'audit.npz', dict(ticks=np.array(AUDIT), inputs=np.stack([x for x, _ in audit]),
                                target=np.stack([y for _, y in audit])))
    np.save(out/'terms.npy', terms.cpu().numpy(), allow_pickle=False)
    torch.save(model.opt.state_dict(), out/'optimizer_20000.pt')
    torch.save(dict(state=codec.state_dict(), arm='Paired', tick=STEPS, source=eight.VISION,
                    model=codec.cfg), out/'vision_20000.pt')


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'vision'):
        args.add_argument('--'+name, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(args.parse_args()))
