"""F436. Hold the retrieved text fixed and compare its use after the gate."""
import json
from pathlib import Path
import sys
import time

import numpy as np

from audit257 import digest, load
import backoff_probe as calc
import trust_panel as bank

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00424-subword-backoff.json'
PARENT = 'f04f6b329beef6b42d39b9c9394f7f521a2ae7563f1956d7ccc619604e6592f9'
CODE = ('subword_backoff', 'backoff_probe', 'test_subword_backoff', 'audit436',
        'audit257', 'hedge_probe', 'trust_panel', 'indirect_probe', 'datecal_probe')
eq = np.testing.assert_array_equal


def write(path, data):
    with path.open('x') as f:
        json.dump(data, f, sort_keys=True, allow_nan=False)
        f.write('\n')


def read(root):
    prior = root/'exp_00430/001_trust'
    assert digest(prior/'verified.json') == digest(prior/'scores.json') == PARENT
    scores = load(prior/'verified.json')
    assert digest(prior/'setup.json') == scores['setup']
    assert digest(prior/'records.npz') == scores['raw']
    pinned = load(prior/'setup.json')
    assert len(pinned['observations']) == 7 and all(row['value'] == 0 for row in pinned['observations'])
    assert digest(SPEC.with_suffix('.md')) == load(SPEC)['plan_sha256']
    code = {k: digest(HERE/(k+'.py')) for k in CODE}
    assert all(pinned['code'][k] == code[k] for k in code if k in pinned['code'])
    info = dict(f430=PARENT, code=code, spec_sha256=digest(SPEC), numpy=np.__version__, device='cpu')
    with np.load(prior/'records.npz') as z:
        arrays = dict(z)
    return info, arrays, scores, pinned


def qualify(a, ref, setup):
    assert bank.N == 2048 and bank.BANK == 1024
    assert len(a['starts']) == 4096 and (np.diff(np.sort(a['starts'])) >= 128).all()
    assert np.unique(a['text'][:, :64], axis=0).shape == (4096, 64)
    assert np.unique(a['text'][:, 64:96], axis=0).shape == (4096, 32)
    gates, hard = {}, {}
    for missing in (False, True):
        lists = bank.lists(a['query'], a['text'][:, 64:96], a['keys'], a['archive'], a['letters'], missing)
        if not missing:
            groups, flags = bank.qualification(a, lists)
            assert groups == setup['groups'] and len(groups) == 8 and all(flags.values())
        for method in calc.INDEXES:
            for tag in (['Cal', 'Missing'] if missing else ['Present']):
                k = tag+method
                ix = slice(0, 2048) if tag == 'Cal' else slice(2048, 4096)
                eq(lists[method][ix], a[k+'List'])
                chosen, gap = bank.choose(a[k+'List'], a[k+'Price'])
                eq(chosen, a[k+'Choice'])
                eq(gap, a[k+'Margin'])
                if tag == 'Cal':
                    gates[method] = cut = calc.limits(gap)
                    assert cut['Hard'] == ref['cutoffs'][method]['bits'] == a[method+'Cutoff'].item()
                    assert (gap > cut['Hard']).sum() == 102
                    assert (gap > cut['Strict']).sum() <= 20
    for method in calc.INDEXES:
        for scope in calc.CONDITIONS:
            k = scope+method
            _, row, _ = calc.trajectories(k, a, gates[method], 'Hard')
            orig = ref['views'][k]['All']
            assert row['accepted'] == orig['admitted'] and row['bits'] == orig['gated']
            assert row['positions']/2048 == orig['positions']
            assert (row['gain'] > .10 if scope == 'Present' else row['gain'] < -.005)
            hard[k] = row
    return gates, hard


def setup_observations(spec):
    groups = dict(archive=8, prizes=12288, hard=4, causal=32, bounds=4, decision=6)
    obs = []
    for key in ('input', 'control', 'measurement'):
        for target in spec[key]:
            label = target['group']
            n = groups.pop(label)
            assert n >= target['min_count']
            obs.append(dict(group=label, metric='errors', count=n, value=0))
    assert not groups
    return obs


def main(mode, out, root):
    out.mkdir(exist_ok=True, parents=True)
    meta, a, ref, source = read(root)
    cuts, hard = qualify(a, ref, source)
    meta.update(cutoffs=cuts, hard=hard)
    setup = out/'setup.json'
    if mode == 'preflight':
        use = a['PresentLexicalMargin'] > cuts['Lexical']['Hard']
        calc.controls(calc.bits(a['Recent'][2048:2080]),
                      calc.bits(a['PresentLexicalFuture'][:32]), use[:32])
        write(setup, dict(**meta, observations=setup_observations(load(SPEC))))
        print('Calibrated', cuts)
        print('Original savings', {k: r['gain'] for k, r in hard.items()})
        return
    proof = load(setup)
    assert all(t['value'] == 0 for t in proof.pop('observations')) and proof == meta
    tic = time.monotonic()
    report, trace = calc.report(a, cuts, 4361)
    elapsed = time.monotonic()-tic
    raw = out/'records.npz'
    if mode == 'verify':
        with np.load(raw) as z:
            assert set(z.files) == set(trace)
            for k, v in trace.items():
                eq(v, z[k], strict=True)
    else:
        with raw.open('xb') as f:
            np.savez(f, **trace)
        write(out/'resources.json', dict(scoring=elapsed))
    report.update(setup=digest(setup), raw=digest(raw))
    if mode == 'verify':
        assert report == load(out/'scores.json')
    write(out/('verified.json' if mode == 'verify' else 'scores.json'), report)
    print(report['decision'])


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('preflight', 'run', 'verify')
    main(sys.argv[1], *map(Path, sys.argv[2:]))
