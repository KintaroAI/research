"""F178. Audit a capture, compare portable selectors and rescore without torch."""
from pathlib import Path
import hashlib
import json
import sys
import time

import numpy as np
import attention_replay as a
from test_attention_replay import forbidden

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00166-attention-replay.json'
POSITIONS = np.arange(4111, 8176, 32)
CASES = ('validation-1461', 'report-1461', 'validation-1462', 'report-1462')
NAMES = a.METHODS + ('FlatPlugin',)
COLS = list(a.FIELDS)
FIELDS = {k: i for i, k in enumerate(COLS)}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load(p):
    return json.loads(p.read_text())


def write(p, obj):
    p.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def identities(pack, old):
    assert 'torch' not in sys.modules and 'transformers' not in sys.modules
    manifest = load(pack/'manifest.json')
    assert manifest['spec_sha256'] == digest(SPEC)
    assert load(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    assert set(manifest['cases']) == set(CASES)
    for name, sha in manifest['source'].items():
        assert digest(HERE/(name+'.py')) == sha
    r = load(old/'verified.json')
    for seed in (1461, 1462):
        assert digest(old/f'rows-{seed}.npy') == r['seeds'][str(seed)]['sha']
    for case, rec in manifest['cases'].items():
        assert rec['weights'] == load(old/'setup.json')['weights'][str(rec['seed'])]
        assert case == f"{rec['split']}-{rec['seed']}"
        for name, shape in [('qkv', (4,4,8192,3,64)), ('outputs', (4,4,8192,64)), ('text', (8192,))]:
            p = pack/f'{case}-{name}.npy'
            raw = np.load(p, mmap_mode='r', allow_pickle=False)
            assert raw.shape == shape and raw.dtype == (np.uint8 if name == 'text' else np.float32)
            assert digest(p) == rec['files'][name]['sha256']
    return dict(spec_sha256=digest(SPEC), capture=digest(pack/'manifest.json'), old=digest(old/'verified.json'),
                code={name:digest(HERE/(name+'.py')) for name in ('attention_benchmark', 'attention_replay',
                      'attention_example','test_attention_replay')}, numpy=np.__version__, python=sys.version)


def preflight(pack):
    wrong, max_err, max_mass = [], 0., 0.
    for case in CASES:
        truth = np.load(pack/f'{case}-outputs.npy', mmap_mode='r', allow_pickle=False)
        for l in range(4):
            for h in range(4):
                z, _ = a.load_head(pack, case, l+1, h+1)
                data = np.array(z, dtype=np.float64)
                # Batch reference on sampled queries only, complete causal matrix rows.
                logits = data[POSITIONS, 0] @ data[:, 1].T / 8
                logits[np.arange(len(z))[None] > POSITIONS[:, None]] = -np.inf
                p = np.exp(logits-logits.max(1, keepdims=True))
                p /= p.sum(1, keepdims=True)
                src = truth[l, h, POSITIONS]
                max_err = max(max_err, float(np.abs(p @ data[:, 2]-src).max()))
                max_mass = max(max_mass, float(abs(p.sum(1)-1).max()))
                wrong.append(float(abs(p @ (-data[:, 2])-src).max()))
        print('Checked capture', case, 'worst absolute error so far', max_err, flush=True)
    future = max(c['future_error'] for c in load(pack/'manifest.json')['cases'].values())
    obs = [(0,4), (0,len(wrong)), (min(wrong),len(wrong)), (future,4),
           (max_err,len(wrong)*128), (max_mass,len(wrong)*128), (0,forbidden())]
    spec = load(SPEC)
    gates = spec['input']+spec['control']+spec['measurement']
    assert max_err <= 1e-4 and max_mass <= 1e-10 and min(wrong) > .001 and future <= .0001
    return [dict(metric=g['metric'], group=g['group'], count=n, value=v)
            for g,(v,n) in zip(gates, obs, strict=True)]


def compute(pack, case, qpos=POSITIONS, verify=False):
    selectors = {m:m for m in a.METHODS}
    selectors['FlatPlugin'] = a.plugin(HERE/'attention_example.py')
    x = np.empty((4,4,len(qpos),len(selectors),len(COLS)))
    builds = np.zeros((4,4,len(qpos)))
    native = np.load(pack/f'{case}-outputs.npy', mmap_mode='r', allow_pickle=False)
    maxerr = 0.
    for l in range(4):
        for h in range(4):
            z, _ = a.load_head(pack, case, l+1, h+1)
            for j,(pos,row,elapsed) in enumerate(a.rows(z, qpos, selectors)):
                target = native[l,h,pos]
                maxerr = max(maxerr, float(abs(row['Full']['output']-target).max()))
                assert row['Full']['tv'] < 1e-11
                assert row['Tree']['exact_reads'] == row['Recent']['exact_reads'] == 128
                assert row['Tree']['summaries'] == row['Recent']['summaries']
                assert row['Tree']['probes'] <= 9*((pos//32).bit_length())
                assert np.array_equal(np.sort(row['Tree']['exact']), np.sort(row['Time8']['exact']))
                builds[l,h,j] = elapsed
                x[l,h,j] = [[row[m][k] for k in COLS] for m in selectors]
                if verify:
                    # Reconstruct using the dense probability row and raw values.
                    vals = z[:pos+1,2].astype(float)
                    ref = row['Full']['weights']
                    for i, rec in enumerate(row.values()):
                        y = vals.T @ rec['weights']
                        np.testing.assert_allclose(y, rec['output'], atol=1e-10, rtol=1e-10)
                        assert abs(np.maximum(ref-rec['weights'],0).sum()-x[l,h,j,i,0]) < 1e-11
        print(case, 'layer', l+1, 'maximum difference from native', maxerr, flush=True)
    assert maxerr < 1e-4 and np.isfinite(x).all()
    return x, builds, maxerr


def summarize(a1):
    mean = a1.reshape(-1, len(NAMES), len(COLS)).mean(axis=0)
    stats = {}
    for m, row in zip(NAMES, mean, strict=True):
        obs = dict(zip(COLS, row.tolist()))
        obs['rrmse'] = (obs['error2']/obs['norm2'])**.5
        stats[m] = obs
    return stats


def case_result(out, case, old, verify):
    path = out/(case+'-scores.npz')
    if verify:
        source = load(out/'scores.json')['cases'][case]
        assert source['sha256'] == digest(path)
        with np.load(path) as data:
            x, builds, maxerr = data['x'], data['builds'], float(data['maxerr'])
        ix = [0, 47, 127]
        check, _, _ = compute(out/'pack', case, POSITIONS[ix], True)
        np.testing.assert_allclose(x[:,:,ix,:,:-1], check[...,:-1], rtol=1e-10, atol=1e-10)
    else:
        x, builds, maxerr = compute(out/'pack', case)
        np.savez(path, x=x, builds=builds, maxerr=maxerr, fields=COLS, methods=NAMES, positions=POSITIONS)
    assert x.shape == (4,4,128,8,len(COLS)) and np.isfinite(x).all()
    stats = summarize(x)
    layers = [summarize(b) for b in x]
    heads = {f'{l+1}.{h+1}':summarize(x[l,h]) for l in range(4) for h in range(4)}
    m = dict(sha256=digest(path), worst=maxerr, build_ms_per_head=float(builds.sum()/16000),
             overall=stats, layers=layers, heads=heads)
    print(case, 'TV and output error', {n:(round(r['tv'],5),round(r['rrmse'],5))
          for n,r in stats.items()}, flush=True)
    if case.startswith('validation'):
        prior = load(old/'verified.json')
        saved = np.load(old/('rows-'+case.split('-')[1]+'.npy'), allow_pickle=False)[0]
        m['differences'] = {}
        for name, orig in [('Tree','Summaries'), ('Mean','Mean')]:
            r = saved[:,prior['methods'].index(orig)].mean((0,1))
            diff = dict(coverage=stats[name]['remote_mass']-r[0],
                        rrmse=stats[name]['rrmse']-(r[3]/r[4])**.5)
            m['differences'][name] = diff
            print('F174 differences', name, diff)
            assert max(map(abs, diff.values())) <= .001
    assert stats['Tree']['rrmse'] < stats['Mean']['rrmse']
    return m


def main(mode, out, old):
    start = time.perf_counter()
    pack = out/'pack'
    info = identities(pack, old)
    path = out/'setup.json'
    if mode == 'preflight':
        info['observations'] = preflight(pack)
        print(info['observations'])
        write(path, info)
        return
    assert mode in ('run','verify') and all(load(path)[k] == v for k, v in info.items())
    result = dict(setup=digest(path), cases={})
    for case in CASES:
        result['cases'][case] = case_result(out, case, old, mode=='verify')
        assert time.perf_counter()-start < 1800
    assert 'torch' not in sys.modules and 'transformers' not in sys.modules
    if mode == 'verify':
        assert result == load(out/'scores.json')
    write(out/('verified.json' if mode=='verify' else 'scores.json'), result)
    print(mode, 'passed', round(time.perf_counter()-start,2), 's')


if __name__ == '__main__':
    main(sys.argv[1], *map(Path, sys.argv[2:]))
