"""F177. Increase detail only within rejected second-layer nodes."""
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch

from crossed_graph import digest, write
import search_groups_reference as oracle
import search_reader as reader
import search_routes as audit
import search_tree as tree

SPEC = audit.HERE.parent/'tasks/00165-search-groups.json'
TRAIN = '0a77eb848de7ac0de002ac9b827c657e289239a6b3b0f4a76e339fc122f06812'
METHODS = ('Time', 'Interleaved', 'Similar')
ARMS = ('Full', 'Mean+', *METHODS, 'TimeRecent', 'SimilarRecent')
N, T, G = reader.N, reader.T, 8


def layer_two(model, tokens):
    saved = []
    def get(z, _):
        if not saved:
            saved.append(1)
            return reader.sparse(z, 'Mean+')
        saved.append(z)
        # Exit as soon as the normalized layer-two keys are available.
        raise Done
    class Done(Exception):
        pass
    try:
        reader.forward(model, tokens, 'Mean+', attend=get)
    except Done:
        return saved[1]
    raise AssertionError('missing layer')


def nearest(k, centers):
    return (centers.square().sum(-1)[:, None] - 2*(k @ centers.transpose(1, 2))).argmin(-1)


def fit(keys):
    rng = np.random.default_rng(177)
    heads, n, _ = keys.shape
    ix = torch.as_tensor(np.stack([rng.choice(n, G, replace=False) for _ in range(heads)]),
                         device=keys.device)
    centers = keys[torch.arange(heads, device=keys.device)[:, None], ix]
    for _ in range(20):
        ids = nearest(keys, centers)
        onehot = (ids[:, None] == torch.arange(G, device=keys.device)[:, None]).float()
        counts = onehot.sum(-1, keepdim=True)
        centers = torch.where(counts > 0, (onehot @ keys)/counts.clamp_min(1), centers)
    assert torch.isfinite(centers).all()
    return centers


def index(k, v, method, centers):
    """Each level contains [head, node, group, vector]. One linear build."""
    h, t, d = k.shape
    if t % 32:
        raise ValueError('pad complete leaves')
    table = {}
    if method == 'Time':
        # Each rejected node uses eight of its own aligned descendants.
        for l in tree.build(k, v, leaf=32//G):
            n = l.k.size(1)//G
            if n:
                key, val = (x[:, :n*G].unflatten(1, (n, G)) for x in (l.k, l.v))
                table[l.size*G] = key, val, k.new_full((h, n, G), l.size)
        return table
    if method == 'Interleaved':
        ids = (torch.arange(t, device=k.device) % G).expand(h, -1)
    elif method == 'Similar':
        ids = nearest(k, centers)
    else:
        raise ValueError(method)
    groups = ids.view(h, -1, 1, 32) == torch.arange(G, device=k.device)[:, None]
    total = groups.to(k.dtype) @ torch.cat((k, v), -1).view(h, -1, 32, 2*d)
    counts = groups.to(k.dtype).sum(-1)
    width = 32
    while True:
        means = total/counts.clamp_min(1).unsqueeze(-1)
        table[width] = (*means.chunk(2, -1), counts)
        n = counts.size(1)//2
        if not n:
            break
        counts, total = (x[:, :2*n].unflatten(1, (n, 2)).sum(2) for x in (counts, total))
        width *= 2
    return table


def grouped_read(q, k, v, pos, plan, table):
    key, value, ids = tree.gather_kv(pos, plan, 32, k, v)
    keys, values, counts = [key], [value], [(ids >= 0).to(q.dtype)]
    for level, ix in plan.rejected:
        a, b, n = (tree.take(x, ix).flatten(2, 3) for x in table[level.size])
        keys.append(a)
        values.append(b)
        counts.append(n.masked_fill((ix < 0).repeat_interleave(G, -1), 0))
    scores = (q.unsqueeze(2)*torch.cat(keys, 2)).sum(-1)/8
    p = (scores + torch.cat(counts, 2).log()).softmax(-1)
    return (p.unsqueeze(-1)*torch.cat(values, 2)).sum(-2)


def second(z, policy, centers, chunk=512):
    q, k, v = z.transpose(0, 1).unbind(2)
    table = index(k, v, policy.removesuffix('Recent'), centers)
    levels = tree.build(k, v)
    method = 'Recent' if policy.endswith('Recent') else 'Mean'
    result = []
    for pos in torch.arange(len(z), device=q.device).split(chunk):
        query = q[:, pos]
        plan = tree.descend(query, levels, tree.local_start(pos), method)
        result.append(grouped_read(query, k, v, pos, plan, table))
    return torch.cat(result, 1).transpose(0, 1).flatten(1)


def predict(model, tokens, arm, centers):
    if arm in ('Full', 'Mean+'):
        return reader.forward(model, tokens, arm)
    layers = iter(range(4))
    def callback(z, _):
        if next(layers) == 1:
            return second(z, arm, centers)
        return reader.sparse(z, 'Recent+' if arm.endswith('Recent') else 'Mean+')
    return reader.forward(model, tokens, arm, attend=callback)


def bind(cache, archive, old):
    assert torch.get_float32_matmul_precision() == 'highest' and '4090' in torch.cuda.get_device_name()
    assert digest(SPEC.with_suffix('.md')) == audit.load(SPEC)['plan_sha256']
    prior = audit.load(old/'setup.json')
    assert prior['code'] == audit.sources(*prior['code'])
    assert audit.load(old/'verified.json')['setup'] == digest(old/'setup.json')
    with (cache/'train.bin').open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == TRAIN
    report = audit.inputs(cache, archive, 'report')
    info = dict(spec_sha256=digest(SPEC), prior=digest(old/'verified.json'),
                report=audit.STREAM['report'], train=TRAIN, device=torch.cuda.get_device_name(),
                code=audit.sources('search_groups', 'search_groups_reference', *prior['code']),
                torch=str(torch.__version__))
    return info, torch.as_tensor(report[:2*T*N+1], device='cuda')


def known(device):
    # A near-constant-frequency rare key inside each leaf needs its own group.
    ids = torch.arange(2048, device=device)
    centers = 8*torch.eye(64, device=device)[:G][None]
    bins = (ids//4) % G
    k = centers[:, bins]
    v = k/8
    pos = torch.arange(1952, 1960, device=device)
    q = centers
    plan = tree.descend(q, tree.build(k, v), tree.local_start(pos))
    good, bad = (grouped_read(q, k, v, pos, plan, index(k, v, m, centers))
                 for m in ('Similar', 'Interleaved'))
    logits = (q @ k.transpose(1, 2)/8).masked_fill(ids > pos[:, None], -torch.inf)
    target = logits.softmax(-1) @ v
    return float((good-target).abs().max()), float((good-bad).abs().amax(-1).min())


def check_heads(z, centers):
    # Compare on actual queries, all intervals and both ranking methods.
    q, k, v = z.transpose(0, 1).unbind(2)
    levels = tree.build(k, v)
    pos = torch.tensor([775, 2039, 4091, 7799], device=k.device)
    x = z.cpu().numpy()
    cc = centers.cpu().numpy()
    errors = []
    for name in ARMS[2:]:
        method = name.removesuffix('Recent')
        table = index(k, v, method, centers)
        for size, (_, _, count) in table.items():
            assert (count.sum(-1) == size).all()
        recent = name.endswith('Recent')
        plan = tree.descend(q[:, pos], levels, tree.local_start(pos), 'Recent' if recent else 'Mean')
        output = grouped_read(q[:, pos], k, v, pos, plan, table).cpu().numpy()
        winners = plan.winners.tolist()
        for j, p in enumerate(pos.tolist()):
            ref, selected = oracle.read(x, p, j, method, cc, recent)
            assert selected == winners[j][j]
            errors.append(float(abs(ref-output[j, j]).max()))
    return errors


def setup(out, cache, archive, old, raw):
    train = torch.as_tensor(np.fromfile(cache/'train.bin', np.uint8, count=4*T).reshape(4,T), device='cuda')
    val = torch.as_tensor(audit.inputs(cache, archive)[:T], device='cuda')
    equal, wrong = known(val.device)
    print('known', equal, 'changed', wrong, flush=True)
    errors, future, replay, index_meta = [], [], [], {}
    for seed in audit.WEIGHTS:
        model = audit.frozen(archive, seed)
        score = reader.score(predict(model, raw[:T], 'Mean+', None), raw[1:T+1])
        target = audit.load(old/'verified.json')['seeds'][str(seed)]['arms']['Mean+']['rows'][0][0]
        replay.append(abs(float(score[:, 0].double().mean())-target))
        torch.cuda.synchronize()
        start = time.monotonic()
        keys = torch.cat([layer_two(model, x)[:, :, 1] for x in train]).transpose(0, 1)
        centers = fit(keys)
        torch.cuda.synchronize()
        elapsed = time.monotonic()-start
        path = out/f'centers-{seed}.npy'
        np.save(path, centers.cpu().numpy())
        index_meta[str(seed)] = dict(sha=digest(path), seconds=elapsed,
                                     counts=[torch.bincount(a, minlength=8).tolist()
                                             for a in nearest(keys, centers)])
        errors.extend(check_heads(layer_two(model, val), centers))
        x = val[:2048]
        y = x.clone()
        y[1553:] = (x[1553:].long()+117) % 256
        for name in ARMS[2:]:
            a, b = predict(model, x, name, centers), predict(model, y, name, centers)
            future.append(float((a[:1553]-b[:1553]).abs().max()))
        print(seed, 'max error', max(errors), 'causal', max(future), 'fit seconds', elapsed, flush=True)
    obs = [(0, 4), (0, 360), (0, len(errors)), (equal, 8), (wrong, 8), (max(replay), 2),
           (max(future), 10), (max(errors), len(errors))]
    spec = audit.load(SPEC)
    gates = spec['input']+spec['control']+spec['measurement']
    assert equal < .0001 and wrong > .001 and max(replay) <= 1e-5 and max(future+errors) <= 1e-4
    return dict(observations=[dict(metric=g['metric'], group=g['group'], count=n, value=v)
                              for g, (v, n) in zip(gates, obs, strict=True)], centers=index_meta)


def result(arms):
    def gain(a, b):
        return reader.paired(np.array(arms[b]['rows'])[:, 0]-np.array(arms[a]['rows'])[:, 0], seed=177)
    def improves(rec):
        return rec['gain'] >= .005 and rec['ci'][0] > 0
    tests = {}
    for m in ('Time', 'Similar'):
        d = {n: gain(m, n) for n in ('Full', 'Mean+', m+'Recent', 'Interleaved')}
        d['pass'] = d['Full']['gain'] >= -.05 and improves(d['Mean+']) and improves(d[m+'Recent'])
        tests[m] = d
    vs = gain('Similar', 'Time')
    return dict(arms=arms, tests=tests, vs_time=vs,
                similarity=improves(vs) and improves(tests['Similar']['Interleaved']))


def measure(out, model, seed, arm, raw, centers, verify):
    path = out/f'{seed}-{arm}.npy'
    if verify:
        data = np.load(path, allow_pickle=False)
        for j in [0, N-1]:
            x = raw[j*T:(j+1)*T+1]
            z = predict(model, x[:-1], arm, centers)
            assert reader.check_score(z, x[1:]) < 1e-4
            np.testing.assert_array_equal(reader.score(z, x[1:]).cpu().numpy(), data[j])
        old = audit.load(out/'scores.json')['seeds'][str(seed)]['arms'][arm]
        assert digest(path) == old['sha']
        stats = {k: old[k] for k in ('seconds', 'peak_MiB')}
    else:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        scores = []
        for x in raw.unfold(0, T+1, T):
            scores.append(reader.score(predict(model, x[:-1], arm, centers), x[1:]))
        torch.cuda.synchronize()
        stats = dict(seconds=time.monotonic()-start, peak_MiB=torch.cuda.max_memory_allocated()/2**20)
        data = torch.stack(scores).cpu().numpy()
        np.save(path, data)
    rec = dict(reader.describe(data), sha=digest(path), **stats)
    print(seed, arm, 'loss, error, s, MiB', *(round(rec[k], 6)
          for k in ('bpb', 'error', 'seconds', 'peak_MiB')), flush=True)
    return rec


@torch.inference_mode()
def main(mode, out, cache, archive, old):
    begin = time.monotonic()
    info, raw = bind(cache, archive, old)
    out.mkdir(parents=True, exist_ok=True)
    path = out/'setup.json'
    if mode == 'preflight':
        write(path, dict(info, **setup(out, cache, archive, old, raw)))
        return
    assert mode in ('run', 'verify') and all(audit.load(path)[k] == v for k, v in info.items())
    records = {}
    for seed in audit.WEIGHTS:
        model = audit.frozen(archive, seed)
        codebook = out/f'centers-{seed}.npy'
        assert digest(codebook) == audit.load(path)['centers'][str(seed)]['sha']
        centers = torch.as_tensor(np.load(codebook), device='cuda')
        arms = {}
        for arm in ARMS:
            arms[arm] = measure(out, model, seed, arm, raw[N*T:], centers, mode == 'verify')
            assert time.monotonic()-begin < 1500
        records[str(seed)] = result(arms)
    passes = max(sum(r['tests'][m]['pass'] for r in records.values()) for m in ('Time','Similar'))
    decision = ('negative', 'inconclusive', 'success')[passes]
    obj = dict(setup=digest(path), seeds=records, decision=decision)
    if mode == 'verify':
        assert obj == audit.load(out/'scores.json')
    write(out/('verified.json' if mode == 'verify' else 'scores.json'), obj)
    print(mode, decision, round(time.monotonic()-begin, 2), 's')


if __name__ == '__main__':
    main(sys.argv[1], *map(Path, sys.argv[2:]))
