"""C58. Online choice using original or exposure-adjusted votes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path

import torch

from benchmark_receptive import make_conjunction_data
from cell_curiosity import BATCH, CLASSES, CELLS, TEST, WIDTH, Group

SEEDS = (44, 45)
POLICIES = ('Random', 'Shared', 'Corrected', 'Periodic')
STEPS = 4096
CHECKS = (0,16,64,256,1024,4096)


def stream(seed):
    x, y, _ = make_conjunction_data(STEPS*BATCH+TEST, n_inputs=2*WIDTH, n_features=2,
                                    n_values=CLASSES, noise=.2, seed=seed)
    return torch.from_numpy(x),torch.from_numpy(y).long()


def corrected_table(counts):
    """Apply the C57 correction in parallel to the four independent cells."""
    f = counts - 1
    scaled = f / (1 + f.sum(1,keepdim=True))
    mass = f.sum(2,keepdim=True)
    factor = mass / scaled.sum(2,keepdim=True).clamp_min(1e-20)
    mixed = (f > 0).sum(2,keepdim=True) > 1
    return torch.where(mixed,1 + scaled * factor,counts) / (mass+CLASSES)


def preview(group, field):
    raw = group.preview(field)
    ids = raw.responses.argmax(2)
    votes = corrected_table(group.counts)[torch.arange(CELLS)[:,None], ids]
    adjusted = (votes-votes.mean(0)).square().mean(0).sum(1)
    return raw.responses, raw.scores, adjusted


def choose(policy, step, scores, adjusted):
    if policy not in POLICIES or not 1 <= step <= STEPS:
        raise ValueError('Unknown step or policy')
    if policy == 'Random' or (policy == 'Periodic' and step % 4 == 0):
        return 0
    use = adjusted if policy == 'Corrected' else scores
    return int(use.mean(0).argmax())


def practice(groups, policy, step, inputs, reveal):
    fields = inputs.split(WIDTH,dim=1)
    before = [preview(g,x) for g,x in zip(groups,fields,strict=True)]
    responses, scores, adjusted = [torch.stack(v) for v in zip(*before)]
    i = choose(policy,step,scores,adjusted)
    answers = [reveal(s,i) for s in range(2)]
    winners = [g.observe(fields[s][i],responses[s,:,i],answers[s]) for s,g in enumerate(groups)]
    return dict(step=step,chosen=i,answers=answers,winners=winners,
                scores=scores.tolist(),adjusted=adjusted.tolist())


@torch.no_grad()
def train(seed, policy, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    x,y = stream(seed)
    groups = [Group(), Group()]
    states, steps = {}, []
    for t in range(STEPS+1):
        if t:
            start = (t-1)*BATCH
            def reveal(s,i):
                return int(y[start+i,s])
            steps.append(practice(groups,policy,t,x[start:start+BATCH],reveal))
        if t in CHECKS:
            assert all(torch.all((g.counts-1).sum((1,2)) == t) for g in groups)
            states[str(t)] = [g.state() for g in groups]
            print(seed,policy,'completed',t,flush=True)
    path = out/f'{seed}-{policy}.json'
    with path.open('x') as f:
        json.dump(dict(seed=seed,policy=policy,steps=steps,states=states),f,allow_nan=False,separators=(',',':'))
        f.write('\n')


def run(out):
    if not __debug__:
        raise RuntimeError('Run with assertions')
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    with ProcessPoolExecutor(max_workers=8) as pool:
        jobs = [pool.submit(train,seed,policy,out) for seed,policy in product(SEEDS,POLICIES)]
        for job in jobs:
            job.result()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    run(parser.parse_args().out)
