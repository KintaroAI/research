"""F101. One generation under frozen language predictors. Loss archives are in nats."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

import early_branch as eb
from early_branch import te, pair
from lock_map import F64

POINTS = (0, 128, 512, 1024, 2048, 4096)
PREFIX = 32
SHIFT = .001
DRAW = 2923
ARMS = ('tree', 'flat', 'pair', 'twins')


def original(base, order):
    for name, digest in F64.items():
        assert te.digest((base / name).read_bytes()) == digest
    ref = eb.check_source(base)['arms'][order]['winner']
    nets, opts, steps = pair.restore(base / f'{order}-winner.pt', ref, eb.SEED)
    # Fixed reporting order S, G. Saved (index 1) learned the first source.
    ix = [int(source == order[0]) for source in 'SG']
    state = eb.fork.model_state(nets, opts, steps)
    return [state[i] for i in ix]


@torch.no_grad()
def perturb(nets, shift=SHIFT):
    rng = torch.Generator().manual_seed(DRAW)
    for a, b in zip(nets[::2], nets[1::2], strict=True):
        for x, y in zip(a.parameters(), b.parameters(), strict=True):
            assert x.data_ptr() != y.data_ptr() and torch.equal(x, y)
            noise = torch.randn(x.shape, generator=rng).to(x.device)
            delta = noise * (shift * x.norm() / noise.norm())
            x.add_(delta)
            y.sub_(delta)


def competitors(state, arm):
    assert arm in ARMS
    copies = 1 if arm == 'pair' else 2
    models = eb.returns.restore([p for p in state for _ in range(copies)], eb.SEED)
    if arm in ('tree', 'flat'):
        perturb(models[0])
    return models


def select(loss):
    """Choose by the observed prefix only. Last axes are targets and candidates."""
    return loss[..., :PREFIX, :].sum(axis=-2, dtype=np.float64).argmin(axis=-1)


def forward(net, rows):
    logits, _ = net(rows[:, :-1])
    return te.losses(logits, rows[:, 1:]).view(-1, te.T)


@torch.inference_mode()
def inspect(nets, rows):
    for net in nets:
        net.eval()
    result = torch.cat([torch.stack([forward(net, batch) for net in nets], -1)
                        for batch in rows.split(32)]).cpu().numpy()
    assert np.isfinite(result).all()
    return result


def tick(models, row, root=None):
    """Only a pair of children runs below a selected parent. Never see the labels."""
    nets, opts, steps = models
    start = 0 if root is None else 2 * int(root)
    active = nets if root is None else nets[start:start+2]
    errors = [forward(net.train(), row[None])[0] for net in active]
    loss = torch.stack([e.detach() for e in errors], -1).cpu().numpy()
    assert np.isfinite(loss).all()
    local = int(select(loss))
    winner = start + local
    opt = opts[winner]
    steps[winner] += 1
    for group in opt.param_groups:
        group['lr'] = .001  # F64's slow optimizer pre-hook multiplies by 0.1.
    opt.zero_grad(set_to_none=True)
    errors[local].mean().backward()
    torch.nn.utils.clip_grad_norm_(nets[winner].parameters(), 1., error_if_nonfinite=True)
    opt.step()
    eb.cold.rate(opt, steps[winner])
    return loss, winner


def fit(folder, order, state, arm, train, test, roots):
    start = time.monotonic()
    models = competitors(state, arm)
    nets, _, steps = models
    initial = np.array(steps)
    tests, log, choices, checkpoints = [], [], [], {}

    def checkpoint(i):
        counts = np.bincount(choices, minlength=len(nets)) if i else np.zeros(len(nets), int)
        np.testing.assert_array_equal(steps, initial + counts)
        tests.append(inspect(nets, test))
        checkpoints[str(i)] = eb.fingerprints(models)
        print(order, arm, i, 'updates', counts.tolist(), 'elapsed',
              round(time.monotonic() - start, 1), flush=True)

    checkpoint(0)
    for i, row in enumerate(train, 1):
        root = roots[i-1] if arm in ('tree', 'twins') else None
        loss, winner = tick(models, row, root)
        log.append(loss)
        choices.append(winner)
        if i in POINTS:
            checkpoint(i)
    np.savez(folder/f'{arm}.npz', test=np.stack(tests), train=np.stack(log),
             choice=np.array(choices, dtype=np.uint8))
    torch.save(eb.fork.model_state(*models), folder/f'{arm}.pt')
    return checkpoints


def run(base, out, order):
    te.configure()
    meta = json.loads((out/'data.json').read_text())
    with np.load(out/'data.npz') as f:
        for k in ('train', 'test'):
            assert te.digest(f[k].tobytes()) == meta['hashes'][k]
        train, test = [torch.tensor(f[k], device='cuda', dtype=torch.long)
                       for k in ('train', 'test')]
    assert train.shape == (4096, 129) and test.shape == (1536, 129)
    state = original(base, order)
    fixed = eb.returns.restore(state, eb.SEED)
    for net in fixed[0]:
        net.requires_grad_(False)
        assert sum(p.numel() for p in net.parameters()) == 562176
    folder = out/order
    folder.mkdir()
    dev = Path(__file__).resolve().parent
    files = {Path(m.__file__).resolve() for m in list(sys.modules.values())
             if getattr(m, '__file__', None) and Path(m.__file__).resolve().parent == dev}
    report = dict(order=order, seed=eb.SEED, draw=DRAW, shift=SHIFT, prefix=PREFIX,
                  gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=dev, text=True).strip(),
                  code={p.name: te.digest(p.read_bytes()) for p in sorted(files)},
                  source=F64, data=meta['hashes'], parents=eb.fingerprints(fixed), arms={})
    print(order, report['gpu'], report['revision'], flush=True)
    # Both trees see exactly the same frozen responses. No suffix contributes to a route.
    frozen = inspect(fixed[0], train)
    roots = select(frozen)
    np.savez(folder/'frozen.npz', train=frozen, test=inspect(fixed[0], test),
             choice=roots.astype(np.uint8))
    for arm in ARMS:
        checkpoints = fit(folder, order, state, arm, train, test, roots)
        assert eb.fingerprints(fixed) == report['parents']
        report['arms'][arm] = checkpoints
        te.save_json(folder, report)
    assert report['arms']['tree']['0'] == report['arms']['flat']['0']
    assert report['arms']['pair']['0'] == report['parents']
    print(order, 'finished', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--order', choices=('SG', 'GS'), required=True)
    args = parser.parse_args()
    run(args.base, args.out, args.order)
