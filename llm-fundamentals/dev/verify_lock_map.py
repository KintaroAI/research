"""F99. Rebuild tied weights, rescore probes, and independently check the lock and capacity decisions."""
import json
from pathlib import Path

import numpy as np
import torch

import lock_map as lm
from verify_branch_size import bs, close, direct, reconstruct, score


# Independent draw from data03 with seeds 2919–2921, one 129-byte window per story.
PLAIN = {'train': '3d318c7ce4e1160a3bbdbd21b0bd5e864d5d4451d9afbc5bd678dc52b00c9a6a',
         'H': '6cf22925f81f2f4187eb6b976a2db69f4ddf699674bbe00acbac18b31f0c63ba',
         'G': 'eba0774fb9a22dd49682f1b359428e2625f96ed4b22e436eaf3ca72b8851d44b'}
SYMBOLS = [32, *range(97, 123)]
POINTS = (16, 32, 64, 128, 144, 160, 256, 512)
MODES = ('fixed', 'exact', 'map', 'lock', 'adapt', 'full')
RATES = {'map': (.01, .03), 'full': (.0001, .0003)}


def check_rows(rows, key):
    alphabet = bytearray(range(256))
    if key != 'H':
        i, j = map(ord, key)
        alphabet[i], alphabet[j] = j, i
    for name, digest in PLAIN.items():
        assert rows[name].shape == (32 if name == 'G' else 512, 129)
        raw = bs.rows_bytes(rows[name])
        assert bs.te.digest(raw if name == 'G' else raw.translate(alphabet)) == digest
    return [SYMBOLS.index(alphabet[c]) for c in SYMBOLS]


def check_lock(saved, record):
    maps = saved['map']['states']
    choices = [maps[str(n)]['mapping'].numpy().argmax(axis=1).tolist() for n in (128, 144, 160)]
    ident = list(range(27))
    perm = choices[-1]
    costs = [saved[k]['online'].numpy().reshape(512, 128)[96:160].mean() for k in ('fixed', 'map')]
    gain = float(costs[0] - costs[1])
    accepted = choices.count(perm) == 3 and sorted(perm) == ident and (perm != ident or gain <= .03)
    assert record['accepted'] == accepted and record['permutation'] == perm
    close(gain, record['gain'], 1e-10)
    for mode in ('lock', 'adapt'):
        stop = 160 if accepted else 512
        assert torch.equal(saved[mode]['online'][:stop*128], saved['map']['online'][:stop*128])
        for n in POINTS:
            if n < 160 or not accepted:
                state = saved[mode]['states'][str(n)]
                assert set(state) == {'mapping'} and torch.equal(state['mapping'], maps[str(n)]['mapping'])
    return perm if accepted else None


@torch.no_grad()
def rebuild(parent, mode, n, state, exact, lock):
    """Install the permutation by indexing embedding rows, without the training wrapper."""
    if mode == 'fixed':
        assert not state
        return parent
    if mode == 'full':
        return reconstruct(parent, 'full', state)
    if mode == 'map' or (mode != 'exact' and (n < 160 or lock is None)):
        return reconstruct(parent, 'map', state)
    permutation = state['permutation']
    assert permutation.dtype == torch.uint8
    assert permutation.tolist() == (exact if mode == 'exact' else lock)
    rest = {k: v for k, v in state.items() if k != 'permutation'}
    if mode == 'adapt':
        result = reconstruct(parent, 'vectors', rest)
        if n == 160:
            assert bs.te.model_hash(result) == bs.te.model_hash(parent)
    else:
        assert not rest
        result = reconstruct(parent, 'map', {'mapping': torch.eye(27)})
    result.embed.weight[SYMBOLS] = parent.embed.weight[[SYMBOLS[j] for j in permutation]]
    return result


def check_training(parent, train, mode, saved, spec):
    online = saved['online'].numpy()
    assert online.dtype == np.float64 and online.shape == (65536,)
    assert np.isfinite(online).all() and online.min() >= 0
    if mode in RATES:
        prefix = saved['prefix'].numpy()
        assert prefix.shape == (2, 16384) and np.isfinite(prefix).all() and prefix.min() >= 0
        means = prefix.mean(1)
        close(means, spec['prefix_means'], 1e-12)
        choice = int(means.argmin())
        assert RATES[mode][choice] == spec['rate']
        np.testing.assert_array_equal(prefix[choice], online[:16384])
        close(prefix[:, :128], np.tile(score(parent, train[:1]), (2, 1)), 1e-5)
    state = saved['states']['512']
    floats = [v for k, v in state.items() if k != 'permutation']
    assert all(v.dtype == torch.float32 for v in floats)
    count = sum(v.numel() for v in floats)
    assert spec['params'] == count
    assert spec['private_bytes'] == sum(v.nbytes for v in state.values())
    assert spec['optimizer_bytes'] == 8*count + 4*len(floats)
    return online


def probe(net, rows, original, controls):
    result = {}
    for name in (*bs.OLD, 'H'):
        child = score(net, rows[name])
        mixed = direct(*original[name], child)[0]
        result[name] = (float(child.mean()), float(mixed.mean()))
    old = {k: result[k][1] - controls[k] for k in bs.OLD}
    return result, old


def measure(parent, rows, original, controls, mode, saved, spec, exact, lock, plain, cache):
    online = check_training(parent, rows['train'], mode, saved, spec)
    trace, prior = direct(*original['train'], online)
    close(prior, spec['return_prior'], 1e-10)
    for n in POINTS:
        state = saved['states'][str(n)]
        net = rebuild(parent, mode, n, state, exact, lock)
        stationary = mode in ('fixed', 'exact') or (mode == 'lock' and lock is not None and n >= 160)
        if n < 512 and not stationary:
            close(score(net, rows['train'][n:n+1]), online[n*128:(n+1)*128], 1e-5)
        point = spec['points'][str(n)]
        close(point['online'], online[:n*128].mean(), 1e-12)
        close(point['routed'], trace[:n*128].mean(), 1e-10)
        # Identical models on the same probes share a single independent scoring pass.
        digest = bs.te.model_hash(net)
        if digest not in cache:
            cache[digest] = probe(net, rows, original, controls)
        probes, old = cache[digest]
        for name, (assigned, routed) in probes.items():
            close(assigned, point['probes'][name]['assigned'])
            close(routed, point['probes'][name]['routed'])
        for name, value in old.items():
            close(value, point['old'][name])
        close(max(old.values()), point['worst'])
    if mode in ('fixed', 'exact') or (mode == 'lock' and lock is not None):
        start = 160 if mode == 'lock' else 0
        close(score(net, rows['train'][start:]), online[start*128:], 1e-5)
    if mode == 'exact':
        close(online, plain['train'], .0001)
        close(score(net, rows['H']), plain['H'], .0001)
    child = score(net, rows['G']).reshape(32, 128)
    g, other = [a.reshape(32, 128) for a in original['G']]
    first = np.array([direct(g[i], other[i], child[i], prior)[0].mean() for i in range(32)])
    close(first, spec['first_return'])
    close(child.mean(1), spec['assigned_return'])
    return dict(online=float(online.mean()), held=probes['H'][0], worst=max(old.values()),
                storage=spec['private_bytes'], first=first)


def decision(arms, exact, lock, record):
    full = arms['full']
    gain = arms['fixed']['held'] - full['held']
    valid = gain > .03 and full['worst'] <= .03
    candidates = ('map', 'lock', 'adapt', 'full') if lock is not None else ('map', 'full')
    eligible = [k for k in candidates if valid and arms[k]['worst'] <= .03 and
                all(arms[k][metric] <= full[metric]+.03 for metric in ('held', 'online'))]
    smallest = min(eligible, key=lambda k: arms[k]['storage'], default=None)
    close(gain, record['gain'])
    assert valid == record['valid'] and smallest == record['smallest']
    assert sorted(eligible) == sorted(record['eligible'])
    delta = {k: arm['first'] - arms['fixed']['first'] for k, arm in arms.items()}
    access = {k: float(d.mean()) for k, d in delta.items()}
    for k, value in access.items():
        close(value, record['access'][k])
    return dict(gain=gain, valid=valid, eligible=eligible, smallest=smallest,
                accepted=lock is not None, correct=lock == exact, access=access,
                over_limit={k: int((d > .03).sum()) for k, d in delta.items()},
                projection=arms['map']['held']-arms['lock']['held'],
                adaptation=arms['lock']['held']-arms['adapt']['held'])


def verify(args):
    bs.te.configure()
    raw = (args.out/'summary.json').read_bytes()
    report = json.loads(raw)
    assert report['script'] == bs.te.digest(Path(lm.__file__).read_bytes())
    base, common, cases, meta = lm.inputs(args)
    assert report['sources'] == meta and report['seed'] == base['seed'] == 2701
    audit = dict(summary=bs.te.digest(raw), orders={})
    for order in ('SG', 'GS'):
        data = report['orders'][order]
        nets, opts, _ = bs.pair.restore(args.base/(order+'-winner.pt'), base['arms'][order]['winner'], 2701)
        assert [[bs.te.model_hash(m), bs.tensors_hash(bs.opt_tensors(o))]
                for m, o in zip(nets, opts, strict=True)] == data['originals']
        if order == 'GS':
            nets.reverse()
        fixed = {k: tuple(score(m, v) for m in nets) for k, v in common.items()}
        controls = {k: float(direct(*fixed[k], fixed[k][0])[0].mean()) for k in bs.OLD}
        reference = base['arms'][order]['winner']['probes']['8192']
        for k, value in controls.items():
            close(value, data['control'][k])
            roles = ('live', 'saved') if order == 'SG' else ('saved', 'live')
            close([a.mean() for a in fixed[k]], [reference[k][r] for r in roles], 1e-5)
        plain = {k: score(nets[0], v) for k, v in cases['H'].items()}
        decisions = {}
        for key in ('H', 'io', 'rs'):
            rows = {**common, **cases[key]}
            exact = check_rows(rows, key)
            record = data['conditions'][key]
            file = args.out/record['file']
            assert bs.te.digest(file.read_bytes()) == record['sha256']
            saved = torch.load(file, map_location='cpu', weights_only=True)
            lock = check_lock(saved, record['lock'])
            original = {**fixed, **{k: tuple(score(m, v) for m in nets) for k, v in cases[key].items()}}
            cache = {}
            measured = {k: measure(nets[0], rows, original, controls, k, saved[k], record['arms'][k],
                                   exact, lock, plain, cache) for k in MODES}
            decisions[key] = decision(measured, exact, lock, record['decision'])
            print('Verified', order, key, decisions[key], flush=True)
        audit['orders'][order] = decisions
    (args.out/'audit.json').write_text(json.dumps(audit, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    verify(lm.cli())
