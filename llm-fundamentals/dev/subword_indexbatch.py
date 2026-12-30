"""F426. Benchmark balanced partitioning by depth, with original prices and posterior."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

import indexbatch_probe as probe
import indexbatch_tree as builder
import subword_timeread as prior
import twotrees_index as tree
from subword_common import HERE, bind, digest, load, observations, write
from subword_countwords import store

SPEC = HERE.parent/'tasks/00414-subword-indexbatch.json'
CODE = sorted(set(prior.CODE) | {'subword_indexbatch', 'test_subword_indexbatch', 'indexbatch_probe',
                                 'indexbatch_tree', 'audit426'})
PIN = 'fc3a7742e4167e9124f565bf7dc1563266ea4080f0b684bad152bd67fec946c0'
eq = np.testing.assert_array_equal
clock = prior.clock
ARMS, PANELS = builder.ARMS, probe.PANELS


def inputs(root):
    p = root/'exp_00421/001_timeread'
    assert digest(p/'verified.json') == PIN
    saved, setup = load(p/'verified.json'), load(p/'setup.json')
    assert saved == load(p/'scores.json') and saved['setup'] == digest(p/'setup.json')
    for k, h in saved['raw'].items():
        assert digest(p/(k+'.npz')) == h
    paths, base, lm, model, data = prior.inputs(root)
    assert setup.pop('observations') and setup == base
    cfg = bind(root/'exp_00257/001_corpus', SPEC, CODE)
    cfg.update(f421=PIN, frozen=base['frozen'], rule=base['rule'], threads=torch.get_num_threads())
    assert cfg['threads'] == 2
    panels = {}
    for label in PANELS:
        pairs, labels, cue, bg, layout = data[label]
        layout['address'] = layout['address'].astype('i4')
        placing = prior.walk if label == '400' else prior.panel
        bank = placing.placement(layout, pairs, bg, 0)
        q = pairs[:, 0, 192:].copy()
        x = bank[layout['address']]
        panels[label] = dict(bank=bank, pairs=pairs, labels=labels, cue=cue, layout=layout, q=q, x=x)
        with np.load(p/(label+'.npz')) as z:
            eq(bank, z['text'])
            eq(q, z['prompt'])
            eq(cue, z['cue'])
            for k in layout:
                eq(layout[k], z[k])
    return cfg, (lm, model), panels, p


def construct(keys, address, name):
    if name == 'Grouped':
        return tree.build(keys, name, 0)
    if name == 'Time':
        return prior.probe.chronological(keys, address)
    return builder.build(keys, *builder.BATCHED[name])


def query_keys(model, q):
    # Preserve F421's original projection batch shape on each bank.
    return prior.old.width.encode(model, np.vstack([q, q[:128]]))[:len(q)]


def fetch(x, price, ranked):
    top = x['layout']['address'][ranked[:, :2]]
    time_ids = top[np.arange(len(top)), price['rank']]
    path = time_ids[:, None] + np.array([-2, -1, 0])
    prompt = prior.blit(x['bank'], x['pairs'], path, x['layout'])
    return top, time_ids, path, prompt


def measure(models, rule, x, name):
    lm, model = models
    t = {}
    torch.cuda.synchronize()
    start = time.perf_counter()
    keys = clock('encode', t, prior.old.width.encode, model, x['x'])
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    index = clock('layout', t, construct, keys, x['layout']['address'], name)
    t['extra'] = int(torch.cuda.max_memory_allocated() - baseline)
    query = clock('query', t, query_keys, model, x['q'])
    # All arms use a single, ordinary width-64 search in physical coordinates.
    path, leaf, ranked = clock('search', t, tree.search, keys, {'Grouped': index}, query, 'Grouped')
    price = clock('price', t, prior.price, lm, x['x'], x['q'], ranked, rule)
    top, chosen, walk, prompt = clock('fetch', t, fetch, x, price, ranked)
    recent = clock('recent', t, prior.old.ref.names, lm, x['pairs'][:, :, -160:].reshape(-1, 160), x['labels'])
    long, mix = clock('walk', t, prior.scores, lm, prompt, x['labels'], recent, price['accepted'])
    t['total'] = time.perf_counter() - start
    return t, dict(keys=keys, query=query, layout=index[0], terms=index[1],
                   path=path, leaf=leaf, ranked=ranked, top=top, time=chosen, walk=walk,
                   recent=recent, long=long, mix=mix, **price)


def compare_archived(source, label, name, answer):
    with np.load(source/(label+'.npz')) as prior_result:
        for item in ('keys', 'query'):
            eq(answer[item], prior_result[item])
        eq(answer['recent'], prior_result['Recent'])
        if name == 'Grouped':
            for item in ('layout', 'terms'):
                eq(answer[item], prior_result[item])
        if name in ('Time', 'Grouped'):
            for item in ('path', 'leaf', 'ranked', 'top', 'time', 'rank', 'features', 'score',
                         'observed', 'reference', 'accepted'):
                eq(answer[item], prior_result[name+'-'+item])
            for item, field in [('walk', 'WalkPath'), ('long', 'WalkLong'), ('mix', 'Walk')]:
                eq(answer[item], prior_result[name+'-'+field])
    assert answer['path'].shape == (len(answer['top']), 1022)
    assert answer['leaf'].shape == (len(answer['top']), 192)
    assert answer['layout'].nbytes == 98304 and answer['terms'].nbytes == 4193792
    assert answer['keys'].nbytes == 6291456


def scan(keys, index):
    addr, summary = index
    assert np.isfinite(summary).all() and summary.dtype == np.float16
    eq(np.sort(addr.ravel()), np.arange(tree.SIZE))
    q = tree.prekey_index.unit(keys[:16])
    _, opened = tree.descend(q, index, (8192,) * 13)
    eq(np.sort(opened), np.tile(np.arange(tree.SIZE), (16, 1)))
    expected = tree.prekey_index.scan(keys, keys[:16])
    eq(tree.finalists(keys, q, opened), expected)
    eq(expected[:, 0], np.arange(16))


def qualify(models, cfg, panels, source):
    from test_subword_indexbatch import Controls, placements
    lm, _ = models
    for device in ('cpu', 'cuda'):
        for rounds in (2, 5):
            placements(device, rounds)
    tests = Controls()
    tests.test_margins()
    tests.test_timing()
    target = {'Grouped': 0, 'Time': 0}
    new = 0
    for label in PANELS:
        x = panels[label]
        refs = prior.prior.controls(lm, x['pairs'], x['labels'], x['cue'])
        layout = x['layout']
        prior.qualify(x['bank'], x['pairs'], x['labels'], layout, layout['home'][:, 2], x['cue'], lm, refs)
        new += int(probe.win(refs['Recent']).sum())
        for name in target:
            t, result = measure(models, cfg['rule'], x, name)
            compare_archived(source, label, name, result)
            target[name] += int(probe.win(result['mix'])[x['cue'] < 128].sum())
            assert all(t[k] > 0 for k in probe.STAGES)
            if label == '400':
                scan(result['keys'], (result['layout'], result['terms']))
        if label == '400':
            for name in builder.BATCHED:
                scan(result['keys'], construct(result['keys'], layout['address'], name))
    assert target == {'Grouped': 71, 'Time': 50} and new == 175
    print('Earlier wins', target, 'recent', new, flush=True)
    gates = dict(sources=2, pairs=576, baselines=2, path=576, placement=4, exhaustive=80,
                 timing=5, thresholds=12)
    cfg['observations'] = observations(SPEC, {k: (0, n) for k,n in gates.items()})


def rounds(models, cfg, panels, data):
    result = []
    for number, order in enumerate(probe.plan()):
        trial = []
        for name in order:
            times = {}
            for label in PANELS:
                times[label], answer = measure(models, cfg['rule'], panels[label], name)
                expected = data[label][name]
                assert set(answer) == set(expected)
                for k in expected:
                    eq(answer[k], expected[k], strict=True)
            trial.append(dict(name=name, panel=times))
        result.append(trial)
        print('Complete matched round', number+1, order, flush=True)
    return result


@torch.no_grad()
def main(mode, out, root):
    torch.set_float32_matmul_precision('highest')
    cfg, models, panels, source = inputs(root)
    setup = out/'setup.json'
    out.mkdir(exist_ok=True, parents=True)
    if mode == 'preflight':
        qualify(models, cfg, panels, source)
        assert prior.frozen(models) == cfg['frozen']
        return write(setup, cfg)
    initial = load(setup)
    assert all(x['value'] == 0 for x in initial.pop('observations')) and cfg == initial
    verify = mode == 'verify'
    table, raw = {}, {}
    for label in PANELS:
        x = panels[label]
        table[label] = dict(home=x['layout']['home'], cue=x['cue'])
        for name in ARMS:
            _, answer = measure(models, cfg['rule'], x, name)
            compare_archived(source, label, name, answer)
            table[label][name] = answer
            key = label+'-'+name
            raw[key] = store(out, key, answer, verify)[0]
        print('Checked all predictions for panel', label, flush=True)
    path = out/'timings.json'
    if not verify:
        write(path, rounds(models, cfg, panels, table))
    assert prior.frozen(models) == cfg['frozen']
    scores = probe.summarize(table, load(path))
    scores.update(raw=raw, timing_sha=digest(path), setup=digest(setup))
    if verify:
        assert scores == load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'), scores)
    print('Batch and Two', scores['decision'], scores['secondary'], flush=True)


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 4 and sys.argv[1] in ('preflight', 'run', 'verify')
    main(sys.argv[1], *map(Path, sys.argv[2:]))
