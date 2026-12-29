"""F175. Compare bounded search in every layer of frozen F157 readers."""
from pathlib import Path
import math
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from crossed import sinusoid
from crossed_graph import digest, write
import search_routes as audit
from search_tree import build, descend, local_start, read

SPEC = audit.HERE.parent/'tasks/00163-search-reader.json'
ARMS = ('Full', 'Mean', 'Recent', 'Mean+', 'Recent+')
T, N = audit.LENGTH, 16


def sparse(qkv, policy, chunk=512):
    """Independent choices per query. Only merge complete, aligned blocks."""
    if policy not in ARMS[1:] or qkv.shape[0] % 128 or qkv.ndim != 4:
        raise ValueError('provide [T, heads, 3, width] and a supported policy')
    q, k, v = qkv.transpose(0, 1).unbind(2)
    tree = build(k, v)
    pieces = []
    for pos in torch.arange(len(qkv), device=q.device).split(chunk):
        query = q[:, pos]
        plan = descend(query, tree, local_start(pos), policy.rstrip('+'))
        pieces.append(read(query, k, v, pos, plan, summaries=policy.endswith('+')))
    return torch.cat(pieces, 1).transpose(0, 1).flatten(1)


def forward(model, tokens, arm, *, attend=sparse):
    """All four layers recompute their own states from the same causal input."""
    if tokens.ndim != 1 or tokens.numel() == 0 or tokens.numel() % 128:
        raise ValueError('expected one padded sequence')
    if arm == 'Full':
        return model(tokens[None].long())[0]
    x = model.embed(tokens.long())+sinusoid(model.width, tokens.device)[:len(tokens)]
    for layer in model.layers:
        qkv = layer.qkv(layer.norm1(x)).unflatten(-1, (-1, 3, 64))
        x = x + layer.out(attend(qkv, arm))
        x = x + layer.down(F.gelu(layer.up(layer.norm2(x)), approximate='tanh'))
    return F.linear(model.norm(x), model.embed.weight)


def score(logits, targets):
    return torch.stack((F.cross_entropy(logits, targets.long(), reduction='none')/math.log(2),
                        logits.argmax(-1).ne(targets)), -1)


def check_score(logits, targets):
    answer = score(logits, targets)
    z = logits.detach().cpu().numpy().astype(np.float64)
    z -= z.max(-1, keepdims=True)
    t = targets.cpu().numpy()
    bits = (np.log(np.exp(z).sum(-1)) - z[np.arange(len(t)), t])/np.log(2)
    assert np.array_equal(answer[:, 1].cpu().numpy(), z.argmax(-1) != t)
    return float(abs(answer[:, 0].cpu().numpy()-bits).max())


def paired(values, seed=175):
    values = np.asarray(values)
    sample = np.random.default_rng(seed).integers(0, len(values), (10000, len(values)))
    return dict(gain=float(values.mean()), ci=np.quantile(values[sample].mean(1), [.025, .975]).tolist(),
                wins=int((values > 0).sum()))


def describe(x):
    x = x.astype(np.float64)
    assert x.shape == (N, T, 2) and np.isfinite(x).all() and (x[..., 0] >= 0).all()
    assert np.isin(x[..., 1], (0, 1)).all()
    return dict(bpb=float(x[..., 0].mean()), error=float(x[..., 1].mean()),
                quarters=x.reshape(N, 4, -1, 2).mean((0, 2)).tolist(), rows=x.mean(1).tolist())


def result(arms):
    def gain(a, b):
        return paired(np.array(arms[b]['rows'])[:, 0]-np.array(arms[a]['rows'])[:, 0])
    vs_full, vs_recent = gain('Mean+', 'Full'), gain('Mean+', 'Recent+')
    passed = vs_full['gain'] >= -.05 and vs_recent['gain'] >= .005 and vs_recent['ci'][0] > 0
    return dict(arms=arms, vs_full=vs_full, vs_recent=vs_recent, mean_effect=gain('Mean+', 'Mean'),
                recent_effect=gain('Recent+', 'Recent'), passed=passed)


def bind(cache, archive, previous):
    assert torch.get_float32_matmul_precision() == 'highest'
    assert '4090' in torch.cuda.get_device_name()
    assert audit.load(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    before, proof = audit.load(previous/'setup.json'), audit.load(previous/'verified.json')
    assert proof['setup'] == digest(previous/'setup.json')
    assert before['code'] == audit.sources(*before['code'])
    assert before['spec_sha256'] == digest(audit.SPEC)
    assert all(s['sha'] == digest(previous/f'rows-{key}.npy') for key, s in proof['seeds'].items())
    data = audit.inputs(cache, archive, 'report')
    assert len(data) == 1024*T+1
    source = data[:T*N].reshape(N, T)
    target = data[1:T*N+1].reshape(N, T)
    assert np.array_equal(source.flatten()[1:], target.flatten()[:-1])
    assert np.array_equal(np.stack([data[i*T:(i+1)*T+1] for i in range(N)])[:, 1:], target)
    info = dict(spec_sha256=digest(SPEC), code=audit.sources('search_reader', *before['code']),
                prior=digest(previous/'verified.json'), report=audit.STREAM['report'],
                device=torch.cuda.get_device_name(), torch=str(torch.__version__))
    return info, torch.as_tensor(source, device='cuda'), torch.as_tensor(target, device='cuda')


def degree(route):
    count = (route.winners >= 0).sum(-1)
    total = sum(((ix >= 0).sum(-1) for _, ix in route.rejected), start=torch.zeros_like(count))
    return torch.stack((count, total), -1)


def check_counts(q, k, v):
    tree = build(k, v)
    pos = torch.arange(q.shape[1], device=q.device)
    cut = local_start(pos)
    mean, recent = (degree(descend(q, tree, cut, method)) for method in ('Mean', 'Recent'))
    assert torch.equal(mean, recent)
    assert (mean[..., 0] == torch.minimum(cut//32, torch.full_like(cut, 4))).all()


def all_open(q, k, v, y):
    pos = torch.tensor([0, 127, 128, 255, 256, 511, 3589, 4095, 8191], device=q.device)
    plan = descend(q[:, pos], build(k, v), local_start(pos), beam=T//32)
    assert all((ids < 0).all() for _, ids in plan.rejected)
    out = read(q[:, pos], k, v, pos, plan, summaries=True)
    return float((out-y[:, pos]).abs().max())


def setup(cache, archive):
    raw = torch.as_tensor(audit.inputs(cache, archive)[:T+1], device='cuda')
    a = raw[:-1]
    altered = a.clone()
    end = T//2+49
    altered[end:-512] = (a[end:-512].long()+101) % 256
    classes = torch.arange(256, device='cuda')
    mock = F.one_hot(classes, 256).float()*20
    assert (score(mock, classes)[:, 0] < 1e-5).all()
    bad = score(mock, classes.roll(1))
    assert (bad[:, 1] == 1).all() and (bad[:, 0] > 28).all()
    full, same, response, equal, readout = [], [], [], [], []
    for seed in audit.WEIGHTS:
        model = audit.frozen(archive, seed)
        for head in audit.dense_heads(model, a):
            check_counts(*head[:3])
            equal.append(all_open(*head))
        z = forward(model, a, 'Full')
        full.append(float(score(z, raw[1:])[:, 0].mean()))
        readout.append(check_score(z, raw[1:]))
        for arm in ARMS[1:]:
            x = forward(model, a, arm)
            y = forward(model, altered, arm)
            readout.append(check_score(x, raw[1:]))
            same.append(float((x[:end]-y[:end]).abs().max()))
            response.append(float((x[-1]-y[-1]).abs().max()))
            print(seed, arm, 'future', same[-1], 'prefix', response[-1], flush=True)
    obs = [(0, 4), (0, T*N), (0, T*16*2), (max(full), T*2), (min(response), 8), (0, 256),
           (max(equal), len(equal)*4*9), (max(same), 8), (max(readout), len(readout)*T)]
    spec = audit.load(SPEC)
    gates = spec['input']+spec['control']+spec['measurement']
    checks = [dict(metric=g['metric'], group=g['group'], count=n, value=v)
              for g, (v, n) in zip(gates, obs, strict=True)]
    print('Admission', checks)
    assert max(full) < 1 and min(response) > 1e-4 and max(equal+same+readout) <= 1e-4
    return dict(observations=checks, dense=full)


def run_arm(out, model, seed, arm, source, target, verify):
    path = out/f'{seed}-{arm}.npy'
    if verify:
        x = np.load(path, allow_pickle=False)
        for j in (0, N-1):
            z = forward(model, source[j], arm)
            assert check_score(z, target[j]) < 1e-4
            np.testing.assert_array_equal(score(z, target[j]).cpu().numpy(), x[j])
        old = audit.load(out/'scores.json')['seeds'][str(seed)]['arms'][arm]
        assert digest(path) == old['sha']
        stats = {k: old[k] for k in ('seconds', 'peak_MiB')}
    else:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        begin = time.monotonic()
        rows = []
        for a, t in zip(source, target, strict=True):
            rows.append(score(forward(model, a, arm), t))
        torch.cuda.synchronize()
        stats = dict(seconds=time.monotonic()-begin, peak_MiB=torch.cuda.max_memory_allocated()/2**20)
        x = torch.stack(rows).cpu().numpy()
        np.save(path, x)
    rec = dict(describe(x), sha=digest(path), **stats)
    print(seed, arm, 'bpb, error, s, MiB', *(round(rec[k], 6)
          for k in ('bpb', 'error', 'seconds', 'peak_MiB')), flush=True)
    return rec


@torch.inference_mode()
def main(mode, out, cache, archive, previous):
    begin = time.monotonic()
    info, src, target = bind(cache, archive, previous)
    out.mkdir(parents=True, exist_ok=True)
    path = out/'setup.json'
    if mode == 'preflight':
        write(path, dict(info, **setup(cache, archive)))
        return
    assert mode in ('run', 'verify') and all(audit.load(path)[k] == v for k, v in info.items())
    records = {}
    for seed in audit.WEIGHTS:
        model = audit.frozen(archive, seed)
        records[str(seed)] = result({arm: run_arm(out, model, seed, arm, src, target, mode == 'verify')
                                     for arm in ARMS})
        assert time.monotonic()-begin < 1500
    decision = ('negative', 'inconclusive', 'success')[sum(r['passed'] for r in records.values())]
    obj = dict(setup=digest(path), seeds=records, decision=decision)
    if mode == 'verify':
        assert obj == audit.load(out/'scores.json')
    write(out/('verified.json' if mode == 'verify' else 'scores.json'), obj)
    print(mode, decision, round(time.monotonic()-begin, 2), 's')


if __name__ == '__main__':
    main(sys.argv[1], *map(Path, sys.argv[2:]))
