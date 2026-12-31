"""F482. Compare native and mapped queries on fixed Bookends keys at six dates."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

from subword_common import HERE, digest, load, observations, fingerprint, write
from subword_open import reader
from subword_countwords import store
from subword_trust import frozen, pinned, ref
from subword_reindex import query
from indirect_probe import bits
from reindex_panel import SCOPES, H, by_date, wrong
from reindex_read import find
import subword_keychain as prior
import keymetric_rank as geom
import keymetric_score as costs
import keymetric_tests as tests

PARENT = 'f6073219c8b90a02e84c0e5e1ba70acd5c73a15a07cb397083263a60e7a46eb7'
SPEC = HERE.parent/'tasks/00470-subword-keymetric.json'
CODE = ('subword_keymetric', 'keymetric_rank', 'keymetric_score', 'keymetric_tests',
        'audit482', 'test_subword_keymetric')
eq = np.testing.assert_array_equal


def native(cfg, a, names, paths, proof, check):
    cfg['model_bytes'] = {}
    for g, (k, path) in enumerate(zip(names, paths, strict=True)):
        m = pinned.model(path)
        assert frozen(m) == proof['states'][k]
        cfg['model_bytes'][k] = sum(p.numel()*p.element_size()
                                    for module in (m.tree, m.key) for p in module.parameters())
        text = a['text'][:, 64:96]
        q = query(m, text, check)
        if check:
            swap = query(m, np.hstack((text[:, 16:], text[:, :16])), False)
            eq(swap[:, ::-1], q)
        if k+'Query' in a:
            eq(q, a[k+'Query'])
        a[k+'Query'] = q
        if g == 0:
            a['G0Read'] = pinned.base.reader.receive(m.tree, a['G0Wire'], 16, 3)[1]
        if g == H-1:
            for d, version in enumerate(names):
                eq(pinned.base.reader.receive(m.tree, a[version+'Wire'], 16, 3)[1], a['BookendsRead'][d])
        assert frozen(m) == proof['states'][k]
        del m
    costs.catalogue(a)


def literal(cfg, a, price):
    seen, target = a['text'][:, 64:96], a['text'][:, 96:]
    for key, loc in [('Direct', a['loc']), ('Displaced', wrong(a['loc']))]:
        a[key] = price(np.hstack((a['source'][loc], seen)), target)
    cfg['checks'] = []
    for j in (0, 1):
        questions = np.flatnonzero(a['loc']//1024 == j)
        def count(read):
            idx = a['loc'][questions]
            return int((read[idx] == a['source'][idx]).all(1).sum())
        latest = count(a['BookendsRead'][0])
        direct, recent, bad = [float(bits(a[k][questions]).mean()) for k in ('Direct', 'Recent', 'Displaced')]
        assert len(questions) == 768 and latest >= .85*768
        assert recent-direct >= .10 and bad-direct >= .20
        cfg['checks'].append(dict(current=latest, original=count(a['G0Read']), recent=recent,
                                  direct=direct, displaced=bad))


def references(cfg, a, parent, price):
    geom.calibrate(a)
    geom.search(a, geom.REFERENCE)
    for scope in SCOPES:
        original = a['Single'+scope+'SavedList'][-1]
        nq, nk = geom.vectors(a, 'NativeRaw')
        eq(geom.rank(nq, nk, a['age'], scope == 'Missing')[1][-1], original)
    rows, cfg['checks_work'] = costs.measure(a, price, cfg['cutoff'], reference=True)
    with np.load(parent/'records.npz') as z:
        for phase in ('Observed', 'Future'):
            keys, values = a.pop(phase+'Code'), a.pop(phase+'Price')
            eq(find(z[phase+'Code'], z[phase+'Price'], keys), values)
        for kind in ('Shift', 'ChainOrth', 'WrongOrth'):
            for suffix in ('Steps', 'Total'):
                eq(a[kind+suffix], z[kind+suffix])
        for scope in SCOPES:
            for new, old in geom.REFERENCE.items():
                key, prev = 'Mixed'+scope+new, scope+old
                eq(a['Single'+scope+new+'List'], z[prev+'Only'])
                eq(a[key+'List'], by_date(z[prev+'Slots']))
                for k in ('Gap', 'Slot', 'Keep'):
                    eq(a[key+k], by_date(z[prev+k]))
                for k in ('Offer', 'Gain'):
                    eq(a[key+k], z[prev+k])
    cfg['oldest'] = {k: v[0] for k, v in rows.items()}


def setup(root, check):
    parent = root/'exp_00474/001_keychain'
    assert digest(parent/'scores.json') == digest(parent/'verified.json') == PARENT
    prior_metrics, prev = load(parent/'verified.json'), load(parent/'setup.json')
    assert prior_metrics['raw'] == digest(parent/'records.npz')
    assert prior_metrics['setup'] == digest(parent/'setup.json')
    assert load(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    cfg, a, names, paths, dense, f457, results, proof = prior.inputs(root)
    base = set(a) | {'anchors'}
    prior.maps.controls()
    prior.calc.controls()
    geom.controls()
    tests.controls()
    prior.anchor_check(cfg, a, names, paths, proof, check)
    lm = reader('Dense', dense, None, None).requires_grad_(False)
    assert frozen(lm) == cfg['reader']
    if check:
        for x in (a['text'][:32], a['text'][:32, :96], a['text'][:32, 64:]):
            ref.causal(lm, x)

    def price(x, y):
        return ref.price(lm, x, y)

    eq(a['Recent'], price(a['text'][:, 64:96], a['text'][:, 96:]))
    prior.baseline(cfg, a, f457, results, price)
    cfg['inputs'] = {k: fingerprint(v) for k, v in a.items()}
    assert all(v['value'] == 0 for v in prev.pop('observations')) and cfg == prev
    a = {k: v for k, v in a.items() if k in base}
    cfg.update(f474=PARENT, spec_sha256=digest(SPEC))
    cfg['code'].update({k: digest(HERE/(k+'.py')) for k in CODE})
    native(cfg, a, names, paths, proof, check)
    literal(cfg, a, price)
    references(cfg, a, parent, price)
    cfg['inputs'] = {k: fingerprint(v) for k, v in a.items()}
    assert frozen(lm) == cfg['reader']
    return cfg, a, lm, price


@torch.no_grad()
def main(mode, out, root):
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.10)
    out.mkdir(parents=True, exist_ok=True)
    check, replay = mode == 'preflight', mode == 'verify'
    begin = time.monotonic()
    cfg, a, lm, price = setup(root, check)
    filepath = out/'setup.json'
    if check:
        cfg['observations'] = observations(SPEC, dict(
            writers=(0, 6), query=(0, 6), access=(0, 4), literal=(0, 2),
            geometry=(0, 3), order=(0, 6), decisions=(0, 5)))
        write(filepath, cfg)
        print('No-change and direct address checks', cfg['checks'])
        return
    control = load(filepath)
    assert all(r['value'] == 0 for r in control.pop('observations')) and cfg == control
    start = time.monotonic()
    geom.search(a, geom.ALL)
    ready = time.monotonic()
    rows, work = costs.measure(a, price, cfg['cutoff'])
    done = time.monotonic()
    ci = tests.bootstrap(tests.contrasts(a))
    assert frozen(lm) == cfg['reader']
    assert all(fingerprint(a[k]) == v for k, v in cfg['inputs'].items())
    digest_raw, _ = store(out, 'records', a, replay)
    result = dict(rows=rows, work=work, intervals=ci, seed=4821, decision=tests.decision(ci),
                  raw=digest_raw, setup=digest(filepath))
    if replay:
        assert result == load(out/'scores.json')
    else:
        write(out/'resources.json', dict(controls=start-begin, ranking=ready-start,
                                         pricing=done-ready, peak=torch.cuda.max_memory_reserved()))
    write(out/('verified.json' if replay else 'scores.json'), result)
    print(result['decision'])


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('preflight', 'run', 'verify')
    main(sys.argv[1], *map(Path, sys.argv[2:]))
