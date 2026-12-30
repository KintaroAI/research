"""F417. Freeze each second continuation. Test its access to immutable older archives."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

from subword_common import HERE, bind, digest, fingerprint, load, observations, write
from subword_countwords import store
from subword_recursion import panel
from subword_keydrift import base, model, project, refresh, standalone
import subword_keydrift as prior
import vintage_probe as probe

SPEC = HERE.parent/'tasks/00405-subword-vintages.json'
MODULES = prior.MODULES+['subword_vintages', 'vintage_probe', 'test_subword_vintages', 'audit417']
SOURCES = {
    354: prior.SOURCES[354],
    396: prior.SOURCES[396],
    403: ('generations', '2d1759da8a0c42eab8db60504d809121a9d92fa22af59f93fba0308906e71a5e'),
    406: ('keydrift', '7752426bb4b0c6d8daabae82708921fc2aa5b3e0dbb5e882566d88ef5fbd0391'),
    411: ('pairpractice', '0400babbae207f79c61962cbd438fbe2cc3ee12f9afad6498164200e7b9f5f0f')}
ARMS = {'Split': 354, 'Practice': 396, 'First': 403, 'Latest': 403, 'Pair': 411}
eq = np.testing.assert_array_equal


def inputs(root):
    source = root/'exp_00257/001_corpus'
    cfg = bind(source, SPEC, MODULES)
    assert '3090' in cfg['device']
    p, reports, setup = {}, {}, {}
    for n, (name, sha) in SOURCES.items():
        loc = p[n] = root/f'exp_{n:05d}'/('001_'+name)
        assert digest(loc/'verified.json') == digest(loc/'scores.json') == sha
        cfg['f'+str(n)] = sha
        r = reports[n] = load(loc/'verified.json')
        assert digest(loc/'setup.json') == r['setup']
        s = setup[n] = load(loc/'setup.json')
        assert s['device'] == cfg['device'] and s['f257'] == cfg['f257']
    for n in [396, 403, 406]:
        assert setup[n]['f354'] == cfg['f354']
    for n in [403, 406, 411]:
        assert setup[n]['f396'] == cfg['f396']
    assert setup[411]['f403'] == cfg['f403']
    for k in ['data', 'rate', 'initial']:
        assert setup[403][k] == setup[411][k]

    ids = panel(source, 'report').astype('<u2')
    assert ids.shape == (2048, 64)
    cfg.update(records=fingerprint(ids), versions={})
    weights, records = {}, {}
    for k, n in ARMS.items():
        path = weights[k] = p[n]/(k+'.pt')
        sha = cfg['versions'][k] = digest(path)
        assert sha == reports[n]['training'][k]['weights']
        f = p[n]/(k+'.npz')
        assert digest(f) == reports[n]['raw'][k]
        fields = ['ids', 'new', 'wire']
        if k != 'Split':
            fields += ['oldwire', 'old']
        if k in probe.MODELS:
            fields += ['middlewire', 'middle']
        with np.load(f) as data:
            z = records[k] = {key: data[key] for key in fields}
        eq(ids, z['ids'], strict=True)
        if k != 'Split':
            eq(records['Split']['wire'], z['oldwire'], strict=True)
            if k in probe.MODELS:
                eq(records['Practice']['wire'], z['middlewire'], strict=True)
            for label in set(fields) & {'old', 'middle', 'new'}:
                exact = np.all(z[label] == ids, 1).sum()
                assert exact == reports[n]['results'][k]['read'][label]['exact']
    ranks = p[406]/'ranks.npz'
    assert digest(ranks) == reports[406]['raw']['ranks']
    return cfg, records, weights, ranks


def collect(records, weights, check):
    raw, matching = {}, {}
    for k, path in weights.items():
        m = model(path)
        before = base.state(m)
        assert not m.training and not any(p.requires_grad or p.grad is not None for p in m.parameters())
        record = records[k]
        ids = record['ids']
        roots, children = base.reader.send(m.tree, ids, 16)
        new = base.reader.receive(m.tree, roots, 16, 3)[1]
        eq(roots, record['wire'], strict=True)
        eq(new, record['new'], strict=True)
        # As in F406, use 128 independent 16-subword inputs per batch.
        single = standalone(m, ids.reshape(-1, 16))
        eq(single, children, strict=True)
        query = project(m, single)
        if check:
            changed = ids.copy().reshape(-1, 4, 16)
            mask = np.arange(4) != np.arange(2048)[:, None] % 4
            changed[mask] = (changed[mask]+127) % 10000
            other = base.reader.send(m.tree, changed.reshape(-1, 64), 16)[1]
            eq(other[~mask.ravel()], single[~mask.ravel()], strict=True)
            assert np.any(other[mask.ravel()] != single[mask.ravel()], 1).all()
        v = raw[k] = dict(new=new, query=query)
        for label in probe.DATES:
            field = label.lower()
            if field not in record:
                continue
            old, keys = refresh(m, record[field+'wire'])
            eq(old, record[field], strict=True)
            intact = np.all(old == ids, 1)
            matching[k+label] = int(intact.sum())
            eq(keys[intact.repeat(4)], query[intact.repeat(4)], strict=True)
            v[field], v['refresh'+label] = old, keys
        assert before == base.state(m)
        del m
        print(k, 'reads and projections matched', flush=True)
    return raw, matching


def anchors(raw, ranks, ref):
    target = np.arange(2048)[:, None] % 1024
    first = {}
    with np.load(ref) as known:
        for name in probe.ANCHORS:
            for field in (name, name+'Ties'):
                eq(known[field], ranks[field], strict=True)
            first[name] = int((ranks[name][:, :, 0] == target).sum())
    assert first == dict(Initial=2032, Cycled=6, PracticeSaved=949,
                         PracticeRefresh=3226, PracticeFresh=3237)
    return first


@torch.no_grad()
def main(mode, out, root):
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.12)
    out.mkdir(exist_ok=True, parents=True)
    setup = out/'setup.json'
    cfg, records, weights, ref = inputs(root)
    ids = records['Split']['ids']
    start = time.monotonic()
    raw, matching = collect(records, weights, mode == 'preflight')
    seconds = time.monotonic()-start
    cfg.update(matching=matching, arrays={k: {j: fingerprint(v) for j, v in a.items()}
                                        for k, a in raw.items()})
    if mode == 'preflight':
        probe.controls()
        ranks = probe.rankings({k: raw[k] for k in ('Split', 'Practice')})
        cfg['anchors'] = anchors(raw, ranks, ref)
        counts = dict(records=len(ids), versions=len(weights), roots=len(probe.MODELS),
                      quotes=len(ids)*4, refresh=min(matching.values()), anchors=len(cfg['anchors']),
                      allocation=2, rules=7)
        cfg['observations'] = observations(SPEC, {k: (0, v) for k, v in counts.items()})
        write(setup, cfg)
        print('Anchors', cfg['anchors'], 'readable', matching)
        return
    admitted = load(setup)
    first = admitted.pop('anchors')
    assert all(x['value'] == 0 for x in admitted.pop('observations')) and admitted == cfg
    replay = mode == 'verify'
    hashes = {k: store(out, k, a, replay)[0] for k, a in raw.items()}
    start = time.monotonic()
    ranks = probe.rankings(raw)
    elapsed = time.monotonic()-start
    assert anchors(raw, ranks, ref) == first
    hashes['ranks'] = store(out, 'ranks', ranks, replay)[0]
    report = probe.assess(raw, ranks, ids)
    report.update(raw=hashes, setup=digest(setup))
    if replay:
        assert report == load(out/'scores.json')
    else:
        write(out/'resources.json', dict(extraction=seconds, ranking=elapsed,
                                         peak=torch.cuda.max_memory_reserved()))
    write(out/('verified.json' if replay else 'scores.json'), report)
    print('Top one', {k: v['top'] for k, v in report['views'].items()})
    print('Saved', report['decision'], 'Refresh', report['secondary'])


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('preflight', 'run', 'verify')
    main(sys.argv[1], *map(Path, sys.argv[2:]))
