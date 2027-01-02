"""F679. Ordered reconstruction crossed with overlap consistency and input masking."""
import sys
from pathlib import Path

import numpy as np
import torch

from event_memory.common import configure, dump, gate, sha
from .base import FILES, amp, decode, encode, gpu, host, leaves, load
from .check_windows import check as recount
from .measure import checkpoint, evaluate, fixture, summary, transmit_packet
from .panels import INPUTS, cache, inputs, role_panel, sample, select
from .parent import MASKS, Parent, losses
from .train import fit, mask_schedule

ARMS = ('R', 'RC', 'RP', 'RCP')
STEPS, BATCH, SEED = 12000, 96, 679


def fresh():
    torch.manual_seed(SEED)
    return Parent().cuda()


@torch.no_grad()
def check(out, spec, codec, probe, tok, stories, cfg):
    x = gpu(stories[512:4608, 96:112])
    ids = leaves(x)
    original = encode(codec, ids)
    read = (decode(codec, original) == ids).all(2).all(1).float().mean().item()
    data = role_panel(tok)
    role = host(probe.predict(encode(codec, gpu(data['x'][:, 4:12]))))
    familiar = data['family'] < 2
    accuracy = (role[familiar] == data['y'][familiar]).all(1).mean()
    net = fresh()
    pilot = original[:512]
    zero = torch.full((len(pilot),), -1, device='cuda')
    with amp():
        packet = net.pack(codec, pilot, zero)
        original_value = net.expand(codec, packet)
        restored = fresh()
        restored.load_state_dict(net.state_dict())
        independent = restored.expand(codec, transmit_packet(packet)[0])
        wrong = restored.expand(codec, packet.roll(1, 0))
        invariant = []
        for key in ('left', 'middle', 'right'):
            ix = MASKS[key]
            damaged = pilot.clone()
            damaged[:, ix] = float('nan')
            same = torch.equal(net.pack(codec, pilot, zero+1+ix), net.pack(codec, damaged, zero+1+ix))
            invariant.append(('invariant', key, len(pilot), same))
    wrong_ids = decode(codec, wrong[:, [0, 2]]).flatten(1)
    # Check the corruption on the parts the initial model can already decode.
    good_ids = decode(codec, original_value[:, [0, 2]]).flatten(1)
    assert (good_ids == x[:512]).all(1).float().mean() >= .95
    damaged_rate = (wrong_ids == x[:512]).all(1).float().mean().item()
    gate(out, spec, [('verified', 'assets', len(FILES)+len(INPUTS), 1),
                     ('isolated', 'payload', len(pilot), torch.equal(original_value, independent)),
                     *invariant, ('exact', 'original', len(x), read),
                     ('exact', 'role', int(familiar.sum()), accuracy),
                     ('exact', 'shuffled', len(wrong_ids), damaged_rate),
                     ('exact', 'fixture', 4, fixture())])
    dump(out/'setup.json', dict(cfg, spec=sha(spec), files={**FILES, **INPUTS},
         qualification=sha(out/'qualification.json'), batch=BATCH, steps=STEPS,
         parameters=sum(w.numel() for w in net.parameters())))


def train_one(arm, codec, probe, targets, pilot, out):
    print('Training', arm)
    net = fresh()
    drop = mask_schedule(BATCH, 'P' in arm)

    def inspect(model):
        results = {}
        for variant in ('clean', 'middle'):
            score, _ = evaluate(codec, probe, model, pilot, variant, arm)
            summary(variant, score)
            results[variant] = score
        return results

    def objective(x):
        return losses(codec, net, x, drop, 'C' in arm)

    trace = fit(net, objective, targets, BATCH, .0003, inspect, (500, 3000, 6000, STEPS))
    torch.save(net.state_dict(), out/f'{arm}.pt')
    dump(out/f'{arm}.json', trace)


def measure(out, panels, codec, probe, arm, net, variants, audit):
    report = {}
    for variant in variants:
        scores = {}
        for dataset, panel in panels.items():
            key = f'{arm}-{variant}-{dataset}'
            score, row = evaluate(codec, probe, net, panel, variant, arm, audit)
            checkpoint(out, key, row, audit)
            if audit:
                assert recount(row, score, variant)
            scores[dataset] = score
            summary(key, score)
        s, f = scores['stories'], scores['roles']['roles']['familiar']
        scores['met'] = bool(min(s['windows'][1], s['passage'], s['triple']) >= .95*s['n']
                             and f['exact'] >= .95*f['n'])
        report[variant] = scores
    return report


def main(mode, root, out, spec):
    out.mkdir(exist_ok=True, parents=True)
    cfg = configure(SEED)
    codec, probe, tok, stories, index, stream = inputs(root)
    if mode == 'check':
        return check(out, spec, codec, probe, tok, stories, cfg)
    assert mode in ('fit', 'audit')
    setup = load(out/'setup.json')
    assert setup['spec'] == sha(spec) and setup['qualification'] == sha(out/'qualification.json')
    audit = mode == 'audit'
    panels = dict(stories=select(stories, index, tok, stream), roles=role_panel(tok))
    pilot = select(stories, index, tok, stream, 'pilot')
    starts, draws = sample(stream, STEPS, BATCH, SEED)
    checkpoint(out, 'draws', dict(starts=starts), audit)
    report = {}
    for arm in ('original', 'native', 'rewrite'):
        report[arm] = measure(out, panels, codec, probe, arm, None, ['clean'], audit)
    if not audit:
        print('Caching', len(draws), 'natural training triples')
        targets = cache(codec, draws)
    for arm in ARMS:
        if not audit:
            train_one(arm, codec, probe, targets, pilot, out)
        net = fresh()
        net.load_state_dict(torch.load(out/f'{arm}.pt', weights_only=True, map_location='cpu'))
        report[arm] = measure(out, panels, codec, probe, arm, net.eval(), MASKS, audit)
        report[arm]['sha'] = sha(out/f'{arm}.pt')
        report[arm]['passed'] = all(report[arm][k]['met'] for k in ('clean', 'middle'))
        if not audit:
            dump(out/'results.json', report)
    if audit:
        assert report == load(out/'results.json')
        dump(out/'verified.json', report)
        print('All saved predictions, role counts and summaries reproduced.')


if __name__ == '__main__':
    main(sys.argv[1], *map(Path, sys.argv[2:]))
