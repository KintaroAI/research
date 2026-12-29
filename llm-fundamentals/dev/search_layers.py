"""F176. Separate the role of the first layer from the later tree searches."""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from crossed_graph import digest, write
import search_reader as reader
import search_routes as audit

SPEC = audit.HERE.parent/'tasks/00164-search-layers.json'
POLICIES = ('Full1', 'Full2', 'Full3', 'Full4', 'Position', 'Byte', 'ByteRecent')
CONTROLS = ('Full', 'Mean+', 'Recent+')
T, N = reader.T, reader.N


def group_prefix(kv, bins, block=128):
    """For block j accumulate [0, (j-1)*block). Never include a partial block.

    kv shape [time, heads, 2, d]. Use one matrix multiply per block.
    The fixed 256 bucket vocabulary is independent of sequence length.
    """
    t, heads, _, d = kv.shape
    n = t//block
    if n < 1 or t % block or bins.shape != (t,):
        raise ValueError('one bin per byte and complete input blocks required')
    membership = (bins.view(n, block, 1) == torch.arange(256, device=kv.device)).float()
    total = membership.transpose(1, 2) @ kv.float().reshape(n, block, -1)
    counts = membership.sum(1)
    def before(x):
        return torch.cat([torch.zeros_like(x[:2]), x[:-2].cumsum(0)], 0)
    counts = before(counts)
    means = before(total) / counts.clamp_min(1).unsqueeze(-1)
    return means.view(n, 256, heads, 2, d).to(kv.dtype), counts


def grouped(z, bins, block=128):
    """Average within each occupied bin and restore multiplicity in log space."""
    t, heads, _, d = z.shape
    means, counts = group_prefix(z[:, :, 1:], bins, block)
    x = z.view(-1, block, heads, 3, d)
    q = x[:, :, :, 0].transpose(1, 2)
    here = x[:, :, :, 1:]
    prev = torch.cat([torch.zeros_like(here[:1]), here[:-1]], 0)
    k, v = torch.cat((means, prev, here), dim=1).transpose(1, 2).unbind(-2)
    rel = torch.arange(-block, block, device=z.device)
    available = (torch.arange(len(x), device=z.device)[:, None]*block + rel) >= 0
    allowed = available[:, None, :] & (rel <= rel[block:, None])
    mask = torch.zeros_like(allowed, dtype=counts.dtype).masked_fill(~allowed, -torch.inf)
    bias = torch.cat((counts.log().unsqueeze(1).expand(-1, block, -1), mask), -1)
    logits = (q @ k.transpose(-2, -1))/(d**.5)
    y = (logits + bias[:, None]).softmax(-1).to(v.dtype) @ v
    return y.transpose(1, 2).reshape(t, heads*d)


def predict(model, tokens, policy):
    if policy in CONTROLS:
        return reader.forward(model, tokens, policy)
    if policy not in POLICIES:
        raise ValueError(policy)
    layers = iter(range(1, 5))
    def attend(z, _):
        i = next(layers)
        if policy == f'Full{i}':
            q, k, v = z.transpose(0, 1).unbind(2)
            return F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(0, 1).flatten(1)
        if i == 1 and not policy.startswith('Full'):
            bins = torch.arange(len(tokens), device=z.device) % 256 if policy == 'Position' else tokens
            return grouped(z, bins)
        return reader.sparse(z, 'Recent+' if policy == 'ByteRecent' else 'Mean+')
    return reader.forward(model, tokens, policy, attend=attend)


def reference(z, bins, pos):
    """Independent FP64 head zero check, grouping only the safe past."""
    x = z[:, 0].detach().cpu().numpy().astype(np.float64)
    cut = max(0, pos//128*128-128)
    keys, values, count = [], [], []
    idx = bins[:cut].cpu().numpy()
    for group in np.unique(idx):
        subset = x[:cut][idx == group]
        keys.append(subset[:, 1].mean(0))
        values.append(subset[:, 2].mean(0))
        count.append(len(subset))
    seq = x[cut:pos+1]
    keys.extend(seq[:, 1])
    values.extend(seq[:, 2])
    count.extend([1]*len(seq))
    logits = np.array(keys) @ x[pos, 0] / 8 + np.log(count)
    prob = np.exp(logits - logits.max())
    return prob @ values / prob.sum()


def known(device):
    # Orthogonal group keys with contrasting values. Mixed positions lose identity.
    ids = torch.arange(2048, device=device)
    bins = ids//128
    q = F.one_hot(ids % 16, 64).float()*8
    k = F.one_hot(bins, 64).float()*8
    z = torch.stack((q, k, k/8), 1).unsqueeze(1)
    exact = F.scaled_dot_product_attention(q, k, k/8, is_causal=True)
    good, bad = (grouped(z, b) for b in (bins, ids % 256))
    # Queries at the end address eight distinct early groups.
    rows = torch.arange(2016, 2024, device=device)
    return float((good-exact).abs().max()), float((good-bad)[rows].abs().amax(-1).min())


def bind(cache, archive, old):
    assert torch.get_float32_matmul_precision() == 'highest'
    assert '4090' in torch.cuda.get_device_name()
    assert digest(SPEC.with_suffix('.md')) == audit.load(SPEC)['plan_sha256']
    setup = audit.load(old/'setup.json')
    proof = audit.load(old/'verified.json')
    assert proof['setup'] == digest(old/'setup.json')
    assert setup['code'] == audit.sources(*setup['code'])
    assert setup['spec_sha256'] == digest(reader.SPEC)
    for seed in audit.WEIGHTS:
        for arm in CONTROLS:
            row = proof['seeds'][str(seed)]['arms'][arm]
            assert row['sha'] == digest(old/f'{seed}-{arm}.npy')
    raw = audit.inputs(cache, archive, 'report')
    meta = dict(spec_sha256=digest(SPEC), code=audit.sources('search_layers', *setup['code']),
                prior=digest(old/'verified.json'), report=setup['report'], device=torch.cuda.get_device_name(),
                torch=str(torch.__version__))
    return meta, proof['seeds'], torch.as_tensor(raw[:T*N+1], device='cuda')


def preflight(cache, archive, old, source):
    val = torch.as_tensor(audit.inputs(cache, archive)[:T], device='cuda')
    equal, wrong = known(val.device)
    errors, future, replay = [], [], []
    for seed in audit.WEIGHTS:
        model = audit.frozen(archive, seed)
        q, k, v, _ = next(audit.dense_heads(model, val))
        z = torch.stack((q, k, v), 2).transpose(0, 1)
        for bins in (val, torch.arange(T, device=val.device) % 256):
            _, counts = group_prefix(z[:, :, 1:], bins)
            raw = bins.cpu().numpy()
            for j, c in enumerate(counts.cpu().numpy()):
                prefix = raw[:max(0, j-1)*128]
                np.testing.assert_array_equal(c, np.bincount(prefix, minlength=256))
            pred = grouped(z, bins)
            for pos in [255, 256, 333, 1023, 2087, 4096, 7809, 8191]:
                errors.append(float(np.max(abs(reference(z, bins, pos)-pred[pos, :64].cpu().numpy()))))
        for policy in ('Full', 'Mean+'):
            z = predict(model, source[:T], policy)
            ans = float(reader.score(z, source[1:T+1])[:, 0].double().mean())
            want = old[str(seed)]['arms'][policy]['rows'][0][0]
            replay.append(abs(ans-want))
        # Keep enough prefix for several levels and for the selector to prune.
        x = val[:2048]
        y = x.clone()
        y[1577:] = (x[1577:].long()+61) % 256
        for policy in POLICIES:
            a, b = predict(model, x, policy), predict(model, y, policy)
            future.append(float((a[:1577]-b[:1577]).abs().max()))
        print(seed, 'max replay diff', max(replay), 'max prefix diff', max(future), flush=True)
    obs = [(0, 6), (0, 256), (equal, 8), (wrong, 8), (max(replay), 4), (max(future), 14),
           (max(errors), len(errors))]
    spec = audit.load(SPEC)
    gates = spec['input']+spec['control']+spec['measurement']
    checks = [dict(metric=g['metric'], group=g['group'], count=n, value=v)
              for g, (v, n) in zip(gates, obs, strict=True)]
    print('Admission', checks)
    assert equal <= 1e-4 and wrong > .001 and max(replay) <= 1e-5 and max(future+errors) <= 1e-4
    return dict(observations=checks)


def result(arms):
    def gain(a, b):
        return reader.paired(np.array(arms[b]['rows'])[:, 0]-np.array(arms[a]['rows'])[:, 0], seed=176)
    def improves(rec):
        return rec['gain'] >= .005 and rec['ci'][0] > 0
    layers = {k: gain(k, 'Mean+') for k in POLICIES[:4]}
    first = max(layers, key=lambda x: layers[x]['gain']) == 'Full1' and layers['Full1']['gain'] >= .015
    controls = {k: gain('Byte', k) for k in ('Full', 'Mean+', 'Position', 'ByteRecent')}
    repair = (controls['Full']['gain'] >= -.05 and improves(controls['Mean+'])
              and improves(controls['Position']))
    selection = improves(controls['ByteRecent'])
    return dict(arms=arms, layers=layers, byte=controls, first=first, repair=repair, selection=selection,
                passed=repair and selection)


def measure(out, model, seed, arm, raw, verify):
    path = out/f'{seed}-{arm}.npy'
    if verify:
        data = np.load(path, allow_pickle=False)
        for j in [0, N-1]:
            x = raw[j*T:(j+1)*T+1]
            z = predict(model, x[:-1], arm)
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
            scores.append(reader.score(predict(model, x[:-1], arm), x[1:]))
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
    info, previous, raw = bind(cache, archive, old)
    out.mkdir(parents=True, exist_ok=True)
    path = out/'setup.json'
    if mode == 'preflight':
        write(path, dict(info, **preflight(cache, archive, previous, raw)))
        return
    assert mode in ('run', 'verify') and all(audit.load(path)[k] == v for k, v in info.items())
    records = {}
    for seed in audit.WEIGHTS:
        model = audit.frozen(archive, seed)
        arms = {m: previous[str(seed)]['arms'][m] for m in CONTROLS}
        for arm in POLICIES:
            arms[arm] = measure(out, model, seed, arm, raw, mode == 'verify')
            assert time.monotonic()-begin < 1500
        records[str(seed)] = result(arms)
    decision = ('negative', 'inconclusive', 'success')[sum(r['passed'] for r in records.values())]
    obj = dict(setup=digest(path), seeds=records, decision=decision)
    if mode == 'verify':
        assert obj == audit.load(out/'scores.json')
    write(out/('verified.json' if mode == 'verify' else 'scores.json'), obj)
    print(mode, decision, round(time.monotonic()-begin, 2), 's')


if __name__ == '__main__':
    main(sys.argv[1], *map(Path, sys.argv[2:]))
