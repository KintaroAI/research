"""F00027. Learn a private additive low-rank path on a frozen byte Transformer."""
import argparse
import copy
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

import tiny_experts as te
import two_paths as paths

RANKS = {'Full': 0, 'Rank2': 2, 'Rank8': 8, 'Rank32': 32}


class Extra(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.left = nn.Linear(base.in_features, rank, bias=False)
        self.right = nn.Linear(rank, base.out_features, bias=False)
        nn.init.normal_(self.left.weight, std=.02)
        nn.init.zeros_(self.right.weight)

    def forward(self, x):
        return self.base(x) + self.right(self.left(x))


def fork(parent, rank, seed=2727, private_embed=False):
    branch = copy.deepcopy(parent).cpu()
    if not rank:
        return branch.requires_grad_(True)
    branch.requires_grad_(False)
    if private_embed:
        branch.embed.requires_grad_(True)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        for key, layer in list(branch.named_modules()):
            if isinstance(layer, nn.Linear):
                holder, _, name = key.rpartition('.')
                setattr(branch.get_submodule(holder), name, Extra(layer, rank))
    return branch


def additional(net):
    return {key:v for key,v in net.named_parameters() if v.requires_grad}


def check_parent(net, parent, private_embed=False):
    frozen = {key.replace('.base.', '.'):v for key,v in net.named_parameters() if not v.requires_grad}
    expected = {k:v for k,v in parent.named_parameters() if not (private_embed and k == 'embed.weight')}
    assert list(frozen) == list(expected)
    assert all(torch.equal(v, frozen[k]) for k,v in expected.items())


def restore(parent, rank, saved, private_embed=False):
    branch = fork(parent, rank, private_embed=private_embed)
    assert saved.keys() == additional(branch).keys()
    result = branch.load_state_dict(saved, strict=False)
    assert set(result.missing_keys) == {k for k,v in branch.named_parameters() if not v.requires_grad}
    assert not result.unexpected_keys
    return branch


def load_parent(source, device):
    checks = {line.split()[1]:line.split()[0] for line in (source/'SHA256SUMS').read_text().splitlines()}
    assert te.digest((source/'Singles-A.pt').read_bytes()) == checks['Singles-A.pt']
    return paths.load_net(source,'Singles','A').to(device).eval().requires_grad_(False)


@torch.inference_mode()
def gpu_predict(net, raw):
    net.eval()
    result = []
    for sample in paths.inputs(raw).split(32):
        sample = sample.to(next(net.parameters()).device)
        logits, _ = net(sample[:, :-1])
        result.append(te.losses(logits, sample[:, 1:]))
    scores = torch.cat(result).double().cpu().numpy() / math.log(2)
    assert len(scores) == len(raw) and np.isfinite(scores).all()
    return scores


def mixed_scores(branch, original):
    rows = {}
    for key, (raw, labels, old) in original.items():
        cost = np.stack([old, gpu_predict(branch, raw)], axis=1)
        rows[key] = paths.assess(cost, labels)
    return rows


def original_scores(parent):
    return {k:(raw, labels, gpu_predict(parent, raw))
            for k, (raw, labels) in paths.streams(paths.fresh_texts())}


def train_one(name, parent, order, data, probe, out, rank=None, private_embed=False):
    rank = RANKS[name] if rank is None else rank
    net = fork(parent, rank, private_embed=private_embed).cuda()
    n = sum(p.numel() for p in additional(net).values())
    arm = dict(name=name, rank=rank, group=1, private=n, records=[], status='complete')
    opt = torch.optim.AdamW(additional(net).values(), lr=.001, betas=(.9,.99), weight_decay=0, fused=True)
    snap = te.make_record(net, probe, 'B', 0, out, arm)
    assert all(snap[k] == te.evaluate(parent, probe[k])[0] for k in probe)
    offsets = torch.arange(te.T+1, device='cuda')
    start = time.perf_counter()
    for step, idx in enumerate(order.unbind(), 1):
        batch = data[idx[:, None]+offsets].long()
        loss = te.train_step(net, opt, batch, step)
        if step in te.CHECKS['B']:
            assert math.isfinite(float(loss))
            if rank:
                check_parent(net, parent, private_embed)
            snap = te.make_record(net, probe, 'B', step, out, arm)
            if step == 512 and snap['B']['bpb'] > 3.0:
                arm['status'] = 'failed acquisition'
                break
    arm['seconds'] = time.perf_counter()-start
    arm['endpoint'] = te.model_hash(net)
    torch.save(dict(branch={k:p.detach().cpu() for k,p in additional(net).items()},
                    optimizer=opt.state_dict(), step=step, rank=rank), out/f'{name}.pt')
    return arm, net


def decision(report):
    ref = report['arms'][0]
    assert ref['name'] == 'Full' and ref['status'] == 'complete'
    accepted = []
    for arm in report['arms']:
        if arm['status'] != 'complete':
            continue
        gap = arm['records'][-1]['B']['bpb'] - ref['records'][-1]['B']['bpb']
        checks = {}
        for start in 'AB':
            key = '512-'+start
            s = arm['mixed'][key]['scores']
            other = ref['mixed'][key]['scores']
            checks[start] = dict(old=s['filter']['A']-s['old']['A'],
                                 new=s['filter']['B']-other['filter']['B'])
        meets = gap <= .15 and all(x['old'] <= .03 and x['new'] <= .15 for x in checks.values())
        arm['decision'] = dict(probe_gap=gap, gaps=checks, quality=meets,
                               within_budget=arm['private'] <= report['parent_n']*.1)
        if meets and arm['decision']['within_budget']:
            accepted.append((arm['private'], arm['name']))
    return min(accepted)[1] if accepted else None


def run(source, out, verify):
    te.configure()
    data, probe, hashes = te.read_data('cuda')
    parent = load_parent(source, 'cuda')
    order = te.streams(data)['B']
    src_report = json.loads((source/'summary.json').read_text())
    assert hashes == src_report['data']
    assert te.digest(order.cpu().numpy().tobytes()) == src_report['order']['B']
    original = original_scores(parent)
    prefix = dict(seed=te.SEED, parent=te.model_hash(parent),
                  parent_n=sum(p.numel() for p in parent.parameters()),
                  stream=src_report['order']['B'], data=hashes,
                  script=te.digest(Path(__file__).read_bytes()), device=torch.cuda.get_device_name(),
                  torch=str(torch.__version__))
    out.mkdir(exist_ok=True, parents=True)
    if (out/'summary.json').exists():
        report = json.loads((out/'summary.json').read_text())
        # F00027 archives predate the optional private embedding argument.
        if verify and report['script'] == 'd54ec551893eafd17c5988ac3f83826379898fe4070324e7917262b5b18fd423':
            prefix['script'] = report['script']
        assert all(report[k] == v for k,v in prefix.items())
    else:
        assert not verify
        report = dict(prefix, arms=[])
    for i, name in enumerate(RANKS):
        if i < len(report['arms']):
            arm = report['arms'][i]
            assert arm['name'] == name
            if verify:
                saved = torch.load(out/f'{name}.pt', weights_only=True, map_location='cpu')
                net = restore(parent, RANKS[name], saved['branch']).cuda().eval()
                assert arm['endpoint'] == te.model_hash(net)
                assert saved['step'] == arm['records'][-1]['step']
                assert sum(x.numel() for x in saved['branch'].values()) == arm['private']
                for snap in arm['records']:
                    blocks = torch.load(out/f"{name}-B{snap['step']}.pt", weights_only=True)
                    for k in probe:
                        assert snap[k]['bpb'] == blocks[k].double().mean().item()
                        if snap['step'] == 0:
                            assert te.evaluate(parent, probe[k])[0] == snap[k]
                for k in probe:
                    assert te.evaluate(net, probe[k])[0] == arm['records'][-1][k]
                if arm['status'] == 'complete':
                    assert mixed_scores(net, original) == arm['mixed']
                print(name, 'verified', flush=True)
            continue
        assert not verify
        arm, net = train_one(name, parent, order, data['B'], probe, out)
        assert te.model_hash(parent) == prefix['parent']
        if arm['status'] == 'complete':
            arm['mixed'] = mixed_scores(net, original)
        report['arms'].append(arm)
        te.save_json(out, report)
    chosen = decision(report)
    if verify:
        assert chosen == report['selected']
        assert report == json.loads((out/'summary.json').read_text())
    else:
        report['selected'] = chosen
        te.save_json(out, report)
    print('Selected', chosen)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['run','verify','page'])
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    a = parser.parse_args()
    if a.action == 'page':
        from private_page import render
        render(a.out)
    else:
        run(a.source, a.out, a.action == 'verify')
