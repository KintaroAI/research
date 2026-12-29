"""F174. Diagnose bounded retrieval on the actual heads of two F157 readers."""
from pathlib import Path
import json
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

import check_story_depth
from crossed_graph import digest, write
from search_scalar import reference
from search_tree import Route, build, descend, local_start, read
from story_normalized import normalized

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00162-search-routes.json'
WEIGHTS = {1461: '6abba1a8aaec098125d2aeaf02b23c5536c1739b742d9bef6a49d48aadfd7f59',
           1462: '347a9c4f8262a09aa286606ea6130fd061ddab5c05b7d1eef400939e11238b41'}
STREAM = {'validation': 'a35a2ce8c1b9569c80e9f7219ee93a898571f63be8d3e7a8e29459ef006ce364',
          'report': '85a93d7fa0d04e32a4f79d2556141d73eae79ec55e326ce925589f6f5f0c649d'}
METHODS = ('First', 'Recent', 'Rotated', 'Mean', 'Bound', 'Flat', 'Mass', 'Summaries')
METRICS = ('coverage', 'hit', 'remote', 'error2', 'norm2', 'visits', 'rejected')
LENGTH = 8192


def load(path):
    return json.loads(path.read_text())


def sources(*names):
    return {n: digest(HERE/(n+'.py')) for n in names}


def inputs(cache, archive, split='validation'):
    path = cache/(split+'.bin')
    original = load(archive/'verified.json')
    assert original['study'] == 157 and original['qualified'] and original['normalization'] == 'F151'
    assert original['sources_qk']['story_normalized'] == digest(HERE/'story_normalized.py')
    assert digest(path) == STREAM[split] == load(cache/'manifest.json')[split]['sha']
    for seed, sha in WEIGHTS.items():
        name = f'Dense-{seed}'
        assert digest(archive/(name+'-final.pt')) == original['fits'][name]['final']['checkpoint_sha'] == sha
    return np.fromfile(path, np.uint8)


def frozen(archive, seed):
    path = archive/f'Dense-{seed}-final.pt'
    assert digest(path) == WEIGHTS[seed]
    with normalized(capacity=LENGTH):
        model = check_story_depth.load_model(path, 'Dense')
    assert all(len(layer.qkv._forward_hooks) == 1 for layer in model.layers)
    return model.requires_grad_(False).eval().cuda()


def identity():
    assert digest(SPEC.with_suffix('.md')) == load(SPEC)['plan_sha256']
    assert torch.get_float32_matmul_precision() == 'highest'
    return dict(spec_sha256=digest(SPEC), stream=STREAM['validation'],
                weights={str(s): v for s, v in WEIGHTS.items()},
                code=sources('search_routes', 'search_tree', 'search_scalar', 'story_normalized',
                             'crossed', 'check_story_depth'), device=torch.cuda.get_device_name(),
                torch=str(torch.__version__))


def dense_heads(model, tokens):
    """Expose tensors from the genuine dense forward pass."""
    packed, actual, hooks = [], [], []
    for layer in model.layers:
        hooks.append(layer.qkv.register_forward_hook(lambda mod, args, z: packed.append(z)))
        hooks.append(layer.out.register_forward_pre_hook(lambda mod, args: actual.append(args[0])))
    try:
        model(tokens[None].long())
    finally:
        for hook in hooks:
            hook.remove()
    for z, y in zip(packed, actual, strict=True):
        q, k, v = z[0].view(-1, 4, 3, 64).transpose(0, 1).unbind(2)
        yield q, k, v, y[0].view(-1, 4, 64).transpose(0, 1)


def known(device):
    # One coordinate pair per bit. All 128 locations share a memory.
    loc = torch.arange(128, device=device)
    bits = (loc[:, None] >> torch.arange(7, device=device)) % 2
    q = F.pad(F.one_hot(bits, num_classes=2).float().flatten(1), (0, 50))[None]*8
    k = q.repeat_interleave(32, dim=1)
    v = k.roll(43*32, 1)
    levels = build(k, v, bounds=True)
    cut = torch.full_like(loc, 4096)
    counts = []
    for method in ('Mean', 'Bound'):
        ans = descend(q, levels, cut, method)
        counts.append(int((ans.winners[:, :, 0] == loc).sum()))
        assert torch.equal(levels[0].v[0, ans.winners[0, :, 0]], q[0].roll(43, 0))
        cover(ans, cut)
    partial = descend(q.roll(64, 1), levels, cut, "Mean")
    assert int((partial.winners != loc[None, :, None]).all(-1).sum()) == 64
    wrong = descend(q.flip(1), levels, cut, "Mean")
    return sum(counts), int((wrong.winners != loc[None, :, None]).all(-1).sum())


def cover(route, cut, leaf=32):
    """Vectorized partition check using a difference array, diagnostic only."""
    end = int(cut.max())//leaf
    shape = (*route.winners.shape[:2], end+1)
    diff = torch.zeros(shape, dtype=torch.int32, device=cut.device)
    for width, ids in [(1, route.winners)]+[(level.size//leaf, ix) for level, ix in route.rejected]:
        valid = (ids >= 0).int()
        diff.scatter_add_(-1, ids.clamp_min(0)*width, valid)
        diff.scatter_add_(-1, (ids+1)*width, -valid)
    want = torch.arange(end+1, device=cut.device)[None, None] < cut[None, :, None]//leaf
    assert (diff.cumsum(-1) == want).all()


def compare_scalar(q, k, v, pos):
    # Use FP64 for exact route checks so near ties need no exemptions.
    q, k, v = (x[:1].double() for x in (q, k, v))
    q = q[:, pos]
    cut = local_start(pos)
    levels = build(k, v, bounds=True)
    for method in METHODS[:5]:
        ans = descend(q, levels, cut, method)
        cover(ans, cut)
        ix = ans.winners[0].tolist()
        parts = [(l.size, r[0].tolist()) for l, r in ans.rejected]
        raw = k[0].cpu().numpy()
        for i, c in enumerate(cut.tolist()):
            winners, dropped = reference(q[0, i].cpu().numpy(), raw, c, method)
            assert winners == [j for j in ix[i] if j >= 0]
            actual = [(a*w, (a+1)*w) for w, r in parts for a in r[i] if a >= 0]
            assert sorted(actual) == sorted(dropped)


def causal(model, tokens):
    t = len(tokens)//2 + 31
    edited = tokens.clone()
    edited[t:] = (edited[t:].long()+71) % 256
    pos = torch.arange(t-512, t, 32, device=tokens.device)
    for original, changed in zip(dense_heads(model, tokens), dense_heads(model, edited), strict=True):
        def route(args):
            q, k, v, _ = args
            tree = build(k, v, bounds=True)
            ans = descend(q[:, pos], tree, local_start(pos))
            return ans.winners, read(q[:, pos], k, v, pos, ans, summaries=True)
        a, b = route(original), route(changed)
        for x, y in zip(a, b):
            torch.testing.assert_close(x, y, rtol=0, atol=0)


def scan(q, k, v, pos):
    loc = torch.arange(k.size(1), device=k.device)
    logits = q @ k.transpose(1, 2) / 8
    prob = logits.masked_fill(loc > pos[:, None], -torch.inf).softmax(-1)
    old = prob.masked_fill(loc >= local_start(pos)[:, None], 0)
    return old.unflatten(-1, (-1, 32)).sum(-1), prob @ v


def preflight(tokens, archive):
    info = identity()
    hits, misses = known(tokens.device)
    error = 0
    pos = torch.arange(4111, 8176, 32, device=tokens.device)
    for seed in WEIGHTS:
        model = frozen(archive, seed)
        causal(model, tokens)
        for i, (q, k, v, actual) in enumerate(dense_heads(model, tokens)):
            _, full = scan(q[:, pos], k, v, pos)
            error = max(error, float((full-actual[:, pos]).abs().max()))
            if i == 3:
                compare_scalar(q, k, v, pos[::8])
    values = (0, 0, hits/256, misses/128, error, 0, 0)
    counts = (3, 128, 256, 128, 32, 16*2*4*4, 16*2*5)
    spec = load(SPEC)
    gates = spec['input']+spec['control']+spec['measurement']
    obs = [dict(metric=g['metric'], group=g['group'], count=n, value=x)
           for g, n, x in zip(gates, counts, values, strict=True)]
    assert hits == 256 and misses >= 116 and error <= 1e-4, (hits, misses, error)
    return dict(info, observations=obs, single_bit_misses=64, complement_misses=misses)


def direct_ranking(scores, cut):
    mask = torch.arange(scores.size(-1), device=scores.device)*32 >= cut[:, None]
    winners = scores.masked_fill(mask, -torch.inf).argsort(dim=-1, descending=True, stable=True)[..., :4]
    return Route(winners, [], (cut//32).expand_as(scores[:, :, 0]))


def measure(heads, pos):
    q, k, v, actual = heads
    q, cut = q[:, pos], local_start(pos)
    levels = build(k, v, bounds=True)
    mass, full = scan(q, k, v, pos)
    torch.testing.assert_close(full, actual[:, pos], rtol=0, atol=1e-4)
    total = mass.sum(-1)
    assert (total > 0).all()
    best = mass.argmax(-1)
    metrics = []
    for method in METHODS:
        if method == 'Flat':
            route = direct_ranking(q @ levels[0].k.transpose(1, 2), cut)
        elif method == 'Mass':
            route = direct_ranking(mass, cut)
        elif method == 'Summaries':
            route = mean
        else:
            route = descend(q, levels, cut, method)
            if method == 'Mean':
                mean = route
        y = read(q, k, v, pos, route, summaries=method == 'Summaries')
        exact = mass.gather(-1, route.winners).sum(-1)
        hit = (best[..., None] == route.winners).any(-1)
        rejected = sum(((ix >= 0).sum(-1) for l, ix in route.rejected),
                       start=torch.zeros_like(route.visits))
        entries = (exact/total, hit, total, (y-full).square().sum(-1), full.square().sum(-1),
                   route.visits, rejected)
        metrics.append(torch.stack(entries, dim=-1).double().mean(dim=1))
    result = torch.stack(metrics)
    assert torch.isfinite(result).all()
    assert (result[:, :, 0] <= result[METHODS.index('Mass'), :, 0]+1e-6).all()
    return result


def evaluate(out, raw, archive, seed, rows):
    model = frozen(archive, seed)
    pos = torch.arange(4111, 8176, 32, device='cuda')
    assert len(pos) == 128
    record = []
    for i in rows:
        x = torch.as_tensor(raw[i*LENGTH:(i+1)*LENGTH], device='cuda')
        result = torch.stack([measure(z, pos) for z in dense_heads(model, x)])
        record.append(result.cpu().numpy())
        if (i+1) % 8 == 0:
            print(seed, 'rows through', i+1, flush=True)
    return np.stack(record)


def summary(x):
    # Inputs [rows, layers, methods, heads, metrics].
    assert x.shape == (32, 4, len(METHODS), 4, len(METRICS))
    assert np.isfinite(x).all()
    def stats(matrix):
        result = {}
        for method, values in zip(METHODS, matrix, strict=True):
            rec = dict(zip(METRICS, values.tolist()))
            rec['rrmse'] = float(np.sqrt(rec['error2']/rec['norm2']))
            result[method] = rec
        return result
    overall = stats(x.mean((0, 1, 3)))
    by_head = {f'{l+1}.{h+1}': stats(x[:, l, :, h].mean(0)) for l in range(4) for h in range(4)}
    row = x[..., 0].mean((1, 3))
    draws = np.random.default_rng(174).integers(0, 32, (10000, 32))
    tests = {}
    for c in METHODS[:3]:
        delta = row[:, METHODS.index('Mean')]-row[:, METHODS.index(c)]
        tests[c] = dict(gain=float(delta.mean()), ci=np.quantile(delta[draws].mean(1), [.025, .975]).tolist())
    ratio = overall['Mean']['coverage']/overall['Mass']['coverage']
    passed = ratio >= .5 and all(a['gain'] >= .10 and a['ci'][0] > 0 for a in tests.values())
    return dict(overall=overall, by_head=by_head, comparisons=tests, ratio=ratio, passes=passed)


@torch.inference_mode()
def main(mode, out, cache, archive):
    t0 = time.monotonic()
    raw = inputs(cache, archive)
    out.mkdir(parents=True, exist_ok=True)
    setup = out/'setup.json'
    if mode == 'preflight':
        evidence = preflight(torch.as_tensor(raw[:LENGTH], device='cuda'), archive)
        print(evidence['observations'])
        write(setup, evidence)
        return
    assert all(load(setup)[k] == v for k, v in identity().items())
    data = dict(setup=digest(setup), seeds={}, methods=METHODS, metrics=METRICS)
    for seed in WEIGHTS:
        path = out/f'rows-{seed}.npy'
        if mode == 'run':
            x = evaluate(out, raw, archive, seed, range(32))
            np.save(path, x)
        else:
            assert mode == 'verify'
            x = np.load(path, allow_pickle=False)
            saved = load(out/'scores.json')['seeds'][str(seed)]
            assert saved['sha'] == digest(path)
            np.testing.assert_array_equal(x[[0, 31]], evaluate(out, raw, archive, seed, [0, 31]))
        rec = dict(summary(x), sha=digest(path))
        print(seed, 'coverage and relative RMS',
              {m: (round(r['coverage'], 5), round(r['rrmse'], 5)) for m, r in rec['overall'].items()})
        data['seeds'][str(seed)] = rec
        assert time.monotonic()-t0 < 1200
    passed = sum(s['passes'] for s in data['seeds'].values())
    data['decision'] = ('negative', 'inconclusive', 'success')[passed]
    if mode == 'verify':
        assert json.loads(json.dumps(data)) == load(out/'scores.json')
    print(data['decision'], round(time.monotonic()-t0, 2), 'seconds')
    write(out/('verified.json' if mode == 'verify' else 'scores.json'), data)


if __name__ == '__main__':
    main(sys.argv[1], *map(Path, sys.argv[2:]))
