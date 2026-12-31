"""F476. Independent open stories and unchanged compact lexical memory."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

from subword_common import HERE, load, digest, stream, fingerprint, write, observations
from subword_countwords import store
from subword_trust import frozen, pinned, ref
from subword_open import reader
from reindex_panel import writer
import tag_index as tags
import tagtest_data as data
import tagtest_score as calc

SPEC = HERE.parent/'tasks/00464-subword-tagtest.json'
PARENT = '603450843fe9d1ce1fde00140fb8107af046e489cdd61e8248e26c45aa795c62'
MODULES = ('subword_tagtest', 'tagtest_data', 'tagtest_score', 'audit476', 'test_subword_tagtest',
           'story_corpus', 'subword_corpus')
eq = np.testing.assert_array_equal


def inputs(root, cache):
    parent = root/'exp_00471/001_tags'
    assert digest(parent/'scores.json') == digest(parent/'verified.json') == PARENT
    proof, final = load(parent/'setup.json'), load(parent/'verified.json')
    assert digest(parent/'setup.json') == final['setup'] and digest(parent/'records.npz') == final['raw']
    assert all(digest(HERE/(k+'.py')) == sha for k, sha in proof['code'].items())
    assert proof['device'] == torch.cuda.get_device_name() and '4090' in proof['device']
    assert proof['torch'] == str(torch.__version__) and proof['numpy'] == np.__version__
    assert load(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    cfg = {k: proof[k] for k in ('f257', 'f258', 'f430', 'f442', 'f457', 'reader', 'cutoff',
                                  'torch', 'numpy', 'device')}
    cfg.update(f471=PARENT, spec_sha256=digest(SPEC),
               code={**proof['code'], **{k: digest(HERE/(k+'.py')) for k in MODULES}})
    corpus, dense = root/'exp_00257/001_corpus', root/'exp_00258/001_dense'
    assert digest(corpus/'verified.json') == cfg['f257']
    assert digest(corpus/'setup.json') == load(corpus/'verified.json')['setup']
    info = load(corpus/'setup.json')
    assert info['manifest'] == digest(cache/'manifest.json')
    assert all(digest(corpus/k) == v for k, v in info['artifacts'].items())
    assert digest(corpus/'train.bin') == load(corpus/'verified.json')['splits']['train']['sha']
    assert digest(dense/'verified.json') == cfg['f258']
    assert digest(dense/'terminal.pt') == load(dense/'verified.json')['training']['weights']
    assert digest(root/'exp_00430/001_trust/verified.json') == cfg['f430']
    prior = root/'exp_00457/001_reindex'
    assert digest(prior/'verified.json') == cfg['f457']
    assert digest(prior/'setup.json') == load(prior/'verified.json')['setup']
    old = load(prior/'setup.json')
    assert old['cuts']['Lexical'] == cfg['cutoff']
    home = root/'exp_00442/001_lifespan'
    assert digest(home/'verified.json') == cfg['f442']
    paths = [root/x for x in ('exp_00354/001_relative/Split.pt', 'exp_00396/001_stableforecast/Practice.pt',
                             'exp_00411/001_pairpractice/Pair.pt')]
    paths += [home/(writer('Bookends', g)+'.pt') for g in range(3, 6)]
    cfg['weights'] = [digest(p) for p in paths]
    assert cfg['weights'] == [old['checkpoints'][writer('Bookends', g)] for g in range(6)]
    a, cfg['panel'] = data.prepare(cache, corpus)
    a['df'] = tags.frequency(stream(corpus, 'train')[:65536*64].reshape(65536, 64))
    with np.load(parent/'records.npz') as z:
        eq(a['df'], z['df'])
        eq(a['letters'], z['letters'])
        check = tags.addresses(z['source'], a['letters'], a['df'], True)
        for k in calc.METHODS:
            eq(check[k], z[k+'Tags'])
    return cfg, a, paths, old['states'], dense


def archive(a, paths, states):
    wire = np.empty((data.M, 1024), 'u1')
    for g, path in enumerate(paths):
        net = pinned.model(path)
        assert frozen(net) == states[writer('Bookends', g)]
        ids = np.flatnonzero(a['age'] == g)
        assert len(ids) in (680, 684)
        wire[ids] = pinned.base.reader.send(net.tree, a['source'][ids], 16)[0]
        if g == 5:
            a['archive'] = pinned.base.reader.receive(net.tree, wire, 16, 3)[1]
        assert frozen(net) == states[writer('Bookends', g)]
        del net
    a['wire'] = wire


@torch.no_grad()
def main(mode, cache, out, root):
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.10)
    out.mkdir(parents=True, exist_ok=True)
    check, replay = mode == 'preflight', mode == 'verify'
    start = time.monotonic()
    cfg, a, paths, states, dense = inputs(root, cache)
    panel_time = time.monotonic()
    calc.controls()
    archive(a, paths, states)
    lm = reader('Dense', dense, None, None).requires_grad_(False)
    assert frozen(lm) == cfg['reader']
    if check:
        for x in (a['text'][:32], a['text'][:32, :96], a['text'][:32, 64:]):
            ref.causal(lm, x)
    def price(x, y):
        return ref.price(lm, x, y)
    cfg['control'] = calc.qualify(a, price)
    cfg['inputs'] = {k: fingerprint(v) for k, v in a.items()}
    assert frozen(lm) == cfg['reader']
    damaged, off, problem = calc.gates(cfg['control'])
    setup = out/'setup.json'
    if check:
        # A reordered set of identical questions and histories must price identically.
        for k, addresses in [('Direct', a['loc']), ('Wrong', calc.wrong(a['loc']))]:
            idx = np.arange(64)[::-1]
            context = np.hstack((a['archive'][addresses[idx]], a['text'][idx, 64:96]))
            eq(price(context, a['text'][idx, 96:]), a[k][idx])
        cfg['observations'] = observations(SPEC, dict(
            panel=(0, data.N), tokenizer=(0, data.M), readable=(damaged, 24),
            eligible=(off, 4), useful=(problem, 4), ranking=(0, 6), decision=(0, 5)))
        write(setup, cfg)
        for j, row in enumerate(cfg['control']):
            print('Bank', j, row)
        assert damaged == off == problem == 0, 'Do not interpret results on failed controls'
        return
    saved = load(setup)
    assert all(row['value'] == 0 for row in saved.pop('observations'))
    assert saved == cfg and damaged == off == problem == 0
    ready = time.monotonic()
    for k in ('Rare8', 'Rare16'):
        for scope in calc.SCOPES:
            calc.rank(a, k, scope)
    rows, work = calc.evaluate(a, price, cfg['cutoff'])
    intervals = calc.intervals(calc.differences(a))
    done = time.monotonic()
    assert all(fingerprint(a[k]) == value for k, value in cfg['inputs'].items())
    assert frozen(lm) == cfg['reader']
    result = dict(work=work, rows=rows, intervals=intervals, seed=4763, decision=calc.outcome(intervals),
                  raw=store(out, 'records', a, replay)[0], setup=digest(setup))
    if replay:
        assert result == load(out/'scores.json')
    else:
        write(out/'resources.json', dict(panel=panel_time-start, setup=ready-panel_time,
                                        scored=done-ready, peak=torch.cuda.max_memory_reserved()))
    write(out/('verified.json' if replay else 'scores.json'), result)
    print(result['decision'])


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('preflight', 'run', 'verify')
    main(sys.argv[1], *map(Path, sys.argv[2:]))
