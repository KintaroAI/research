"""F474. Chained coordinate maps for six frozen Bookends writing dates."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

from subword_common import HERE, digest, fingerprint, load, observations, stream, write
from subword_countwords import store
from subword_trust import frozen, pinned, ref
from subword_open import reader
from subword_reindex import project, query
from reindex_panel import writer, rotations, H, SCOPES
import reindex_read as cache
import keychain_map as maps
import keychain_scores as calc

SPEC = HERE.parent/'tasks/00462-subword-keychain.json'
PARENT = '2087b22a7e0231ad92aa9e639fa0d8dc7bec8065338241a1966c5d644c2879cd'
CODE = ('subword_keychain', 'keychain_map', 'keychain_scores', 'audit474', 'test_subword_keychain',
        'keymap_probe', 'shortcut_probe', 'keydrift_probe')
eq = np.testing.assert_array_equal


def inputs(root):
    parent = root/'exp_00457/001_reindex'
    source = root/'exp_00257/001_corpus'
    dense = root/'exp_00258/001_dense'
    home = root/'exp_00442/001_lifespan'
    assert digest(parent/'scores.json') == digest(parent/'verified.json') == PARENT
    results, proof = load(parent/'verified.json'), load(parent/'setup.json')
    assert results['raw'] == digest(parent/'records.npz') and results['setup'] == digest(parent/'setup.json')
    assert all(digest(HERE/(k+'.py')) == v for k, v in proof['code'].items())
    assert load(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    assert digest(home/'verified.json') == proof['f442']
    assert digest(source/'verified.json') == proof['f257']
    assert digest(source/'train.bin') == load(source/'verified.json')['splits']['train']['sha']
    assert digest(dense/'verified.json') == proof['f258']
    assert digest(dense/'terminal.pt') == load(dense/'verified.json')['training']['weights']
    assert proof['device'] == torch.cuda.get_device_name() and '4090' in proof['device']
    assert proof['torch'] == str(torch.__version__) and proof['numpy'] == np.__version__
    names = [writer('Bookends', i) for i in range(H)]
    paths = [root/x for x in ('exp_00354/001_relative/Split.pt', 'exp_00396/001_stableforecast/Practice.pt',
                             'exp_00411/001_pairpractice/Pair.pt')]+[home/(k+'.pt') for k in names[3:]]
    stamps = {name: digest(p) for name, p in zip(names, paths, strict=True)}
    assert all(proof['checkpoints'][k] == v for k, v in stamps.items())
    cfg = {k: proof[k] for k in ('f257', 'f258', 'f430', 'f442', 'device', 'numpy', 'torch')}
    cfg.update(f457=PARENT, spec_sha256=digest(SPEC), weights=stamps, reader=proof['frozen'][1],
               cutoff=proof['cuts']['Learned'],
               code={**proof['code'], **{k: digest(HERE/(k+'.py')) for k in CODE}})
    fields = ('loc', 'age', 'vocab', 'records', 'source', 'text', 'Recent', 'BookendsRefresh',
              'G2Query', 'BookendsG5Query', 'BookendsRead')
    fragments = stream(source, 'train')[:2*maps.FIT*16].reshape(2, maps.FIT, 16).copy()
    with np.load(parent/'records.npz') as z:
        a = {k: z[k] for k in fields}
        a['miss'] = ~(z['PresentLexical'] == a['loc'][:, None]).any(-1)
        assert a['miss'].sum() == 585
        for k in names:
            a[k+'Keys'], a[k+'Wire'] = z[k+'Keys'], z[k+'Wire']
    eq(a['age'], rotations(a['loc']))
    eq(a['vocab'][a['records'][1:7]], a['BookendsRead'])
    known = {x.tobytes() for x in fragments[0]}
    a['unseen'] = np.array([not any(x.tobytes() in known for x in row)
                            for row in a['text'][:, 64:96].reshape(-1, 2, 16)])
    cfg['unseen'] = int(a['unseen'].sum())
    cfg['heldout_overlap'] = sum(x.tobytes() in known for x in fragments[1])
    a['fragments'] = fragments
    return cfg, a, names, paths, dense, parent, results, proof


def anchor_check(cfg, a, names, paths, proof, check):
    pairs = []
    for k, path in zip(names, paths, strict=True):
        m = pinned.model(path)
        assert frozen(m) == proof['states'][k]
        packet, key = project(m, a['source'])
        eq(packet, a[k+'Wire'])
        eq(key, a[k+'Keys'])
        if k in ('G2', 'BookendsG5'):
            eq(query(m, a['text'][:, 64:96], check), a[k+'Query'])
        projected = [pinned.project(m, pinned.standalone(m, x)) for x in a['fragments']]
        pairs.append(np.vstack(projected))
        assert frozen(m) == proof['states'][k]
        del m
    a['anchors'] = np.stack(pairs)
    val = a['anchors'][-1, maps.FIT:]
    cfg['identity'] = maps.matching(val, val)
    assert cfg['identity']['self']/maps.FIT > .99 and cfg['identity']['shift']/maps.FIT < .05
    assert cfg['unseen'] >= 1500


def baseline(cfg, a, parent, results, price):
    for name in maps.CONTROL:
        maps.query_lists(a, name)
    rows, cfg['prior_work'] = calc.scores(a, price, cfg['cutoff'], maps.CONTROL)
    with np.load(parent/'records.npz') as z:
        for phase in ('Observed', 'Future'):
            eq(cache.find(z[phase+'Code'], z[phase+'Price'], a[phase+'Code']), a[phase+'Price'])
        for scope in SCOPES:
            for name in maps.CONTROL:
                k = scope+name
                idx = 'Bookends'+k
                assert rows[k] == results['rows'][idx]
                if name == 'Fixed':
                    eq(a[k+'Slots'], maps.banks(z[k]))
                    eq(a[k+'Only'], maps.banks(z[k]))
                else:
                    eq(a[k+'Slots'], z[idx])
                    if scope == 'Present':
                        eq(a[k+'Only'], z[idx+'Only'])
                for label in ('Slot', 'Keep', 'Gap', 'Gain'):
                    eq(a[k+label], z[idx+label])
    cfg['oldest'] = [rows['Present'+name][0]['offered'] for name in maps.CONTROL]
    assert cfg['oldest'] == [1, 447, 377]
    assert all(x['gain'] > 0 for x in rows['PresentRefresh'])


@torch.no_grad()
def main(mode, out, root):
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.10)
    out.mkdir(parents=True, exist_ok=True)
    check, replay = mode == 'preflight', mode == 'verify'
    begin = time.monotonic()
    cfg, a, names, paths, dense, parent, results, proof = inputs(root)
    maps.controls()
    calc.controls()
    anchor_check(cfg, a, names, paths, proof, check)
    lm = reader('Dense', dense, None, None).requires_grad_(False)
    assert frozen(lm) == cfg['reader']
    if check:
        for x in (a['text'][:32], a['text'][:32, :96], a['text'][:32, 64:]):
            ref.causal(lm, x)
    def price(x, y):
        return ref.price(lm, x, y)
    eq(a['Recent'], price(a['text'][:, 64:96], a['text'][:, 96:]))
    baseline(cfg, a, parent, results, price)
    assert frozen(lm) == cfg['reader']
    cfg['inputs'] = {k: fingerprint(v) for k, v in a.items()}
    setup = out/'setup.json'
    if check:
        cfg['observations'] = observations(SPEC, dict(
            writers=(0, 6), anchors=(0, 8192), access=(0, 1536), perturb=(0, 32),
            geometry=(0, 5), mixed=(0, 6), margins=(0, 6)))
        write(setup, cfg)
        print('Anchors', cfg['identity'], 'queries without matches', cfg['unseen'], 'coverage', cfg['oldest'])
        return
    verified = load(setup)
    assert all(x['value'] == 0 for x in verified.pop('observations')) and verified == cfg
    begin_maps = time.monotonic()
    diagnostics = maps.run(a)
    ready = time.monotonic()
    rows, work = calc.scores(a, price, cfg['cutoff'], maps.ALL)
    done = time.monotonic()
    ci = calc.bootstrap(calc.measures(a))
    summary = dict(rows=rows, work=work, intervals=ci, seed=4741, anchors=diagnostics,
                   sensitivity=calc.sensitivity(a), decision=calc.decide(ci), setup=digest(setup))
    assert frozen(lm) == cfg['reader']
    for key, sha in cfg['inputs'].items():
        if key not in ('ObservedCode', 'ObservedPrice', 'FutureCode', 'FuturePrice'):
            assert fingerprint(a[key]) == sha
    summary['raw'] = store(out, 'records', a, replay)[0]
    if replay:
        assert summary == load(out/'scores.json')
    else:
        write(out/'resources.json', dict(controls=begin_maps-begin, maps=ready-begin_maps,
                                         prices=done-ready, peak=torch.cuda.max_memory_reserved()))
    write(out/('verified.json' if replay else 'scores.json'), summary)
    print(summary['decision'])


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('preflight', 'run', 'verify')
    main(sys.argv[1], *map(Path, sys.argv[2:]))
