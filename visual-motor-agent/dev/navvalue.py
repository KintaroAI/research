"""Task 489. Predict a distribution of remaining route lengths from the static code."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

import navlatent as dynamics
import navprobe as base
from pairedbase import initial
from priming_audit import require
from stream_live import save

SEED, STEPS, BATCH = 48901, 4000, 192


class Value(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(64, width, 3, padding=1), nn.SiLU(),
                                 dynamics.Block(width), dynamics.Block(width), nn.SiLU(),
                                 nn.Flatten(), nn.Linear(width*16, 128), nn.SiLU(), nn.Linear(128, 36))

    def forward(self, codes):
        return self.net(3*codes)

    def cost(self, codes):
        return self(codes).softmax(-1) @ torch.arange(36, device=codes.device, dtype=codes.dtype)


def train(net, codes, labels, steps=STEPS, seed=SEED):
    # Uniform over reachable cells. All labels come from training mazes.
    indices = np.random.default_rng(seed).integers(len(codes), size=(steps, BATCH), dtype=np.int64)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    log = []
    for i, batch in enumerate(indices, 1):
        idx = torch.as_tensor(batch, device=codes.device)
        loss = nn.functional.cross_entropy(net(codes[idx]), labels[idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        optimizer.step()
        sched.step()
        log.append(loss.detach())
        if i % 1000 == 0:
            print('Completed', i, 'updates', flush=True)
    terms = torch.stack(log).cpu().numpy()
    require(np.isfinite(terms).all(), 'Nonfinite objective')
    return terms


@torch.no_grad()
def predict(net, codes):
    return np.concatenate([net.cost(z).cpu().numpy() for z in base.chunks(codes)])


def evaluate(data, train_mean):
    values = data['values']
    scores = dict(**base.metrics(data), value=values)
    legal, good, _, masks = base.moves(data)
    rates = base.compare(data, scores)
    errors = {k: float(np.abs(v-data['truth']).mean()) for k, v in
              dict(mean=train_mean, value=values, manhattan=scores['manhattan']).items()}
    def quality(key):
        return base.credit(legal, good, scores[key][data['next']])[masks['choice']]
    d = quality('value')-quality('manhattan')
    paired = dict(better=int((d > 0).sum()), worse=int((d < 0).sum()), same=int((d == 0).sum()))
    a, b = rates['choice'], rates['detour']
    ok = a['value'] > max(a['l2'], a['manhattan']) and b['value'] > b['uniform']
    return scores, dict(groups=rates, spearman={k: base.spearman(data, v) for k, v in scores.items()},
                        mae=errors, paired=paired, useful=ok)


def run(out, vision, reference, dreams):
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    out.mkdir(exist_ok=True, parents=True)
    train_set, held, _, _ = dynamics.sources(reference, dreams)
    codec, _ = initial(vision, 'cuda')
    z = torch.from_numpy(base.encode(codec, train_set['states'])).cuda()
    net = Value().cuda()
    terms = train(net, z, torch.from_numpy(train_set['truth']).cuda())
    torch.save(net.cpu().state_dict(), out/'model.pt')
    net.eval().cuda()
    save(out/'train.npz', train_set)
    save(out/'training.npz', dict(terms=terms))
    held['codes'] = base.encode(codec, held['states'])
    held['values'] = predict(net, torch.from_numpy(held['codes']).cuda())
    save(out/'open.npz', held)
    scores, report = evaluate(held, float(train_set['truth'].mean()))
    base.write(out/'config.json', dict(vision=base.VISION, reference=dynamics.REFERENCE, dreams=dynamics.DREAMS,
                                      torch=str(torch.__version__), steps=STEPS, batch=BATCH, seed=SEED,
                                      count=len(train_set['starts']), params=sum(p.numel() for p in net.parameters())))
    base.write(out/'summary.json', report)
    base.gallery(out, held, scores, report, 'value', 'Learning how far the goal is by route', 474,
                 ['The score is the predicted number of moves left on each true successor board.',
                  'Only training layouts received shortest-route labels. The simulator supplies the legal choices.'])
    print(report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'vision', 'reference', 'dreams'):
        parser.add_argument('--'+name, type=Path, required=True)
    run(**vars(parser.parse_args()))
