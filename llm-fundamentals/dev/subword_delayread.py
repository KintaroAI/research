"""F486. The same record is queried after zero, 32 or 96 unobserved wordpieces."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

from subword_common import HERE, digest, load, observations, fingerprint, write, stream
from subword_open import reader
from subword_countwords import store
from subword_trust import ref, frozen
from indirect_probe import ngrams
from reindex_panel import writer
import subword_tagtest as old
import subword_silence as trust
import delayread_data as data
import delayread_score as task
import delayread_test as verdict

SPEC = HERE.parent/'tasks/00474-subword-delayread.json'
F483 = 'f5941aec228e26e2c02570e74a02b8ccd1991d93271ba50e4d1b55809cf87ef4'
CODE = ('subword_delayread', 'delayread_data', 'delayread_score', 'delayread_test',
        'audit486', 'audit486_data', 'test_subword_delayread', 'audit311', 'suffix_panel', 'subword_recheck')
eq = np.testing.assert_array_equal


def archives(out, root, cache):
    earlier = root/'exp_00476/001_tagtest'
    prior = root/'exp_00483/001_silence'
    assert digest(prior/'verified.json') == digest(prior/'scores.json') == F483
    original = load(prior/'verified.json')
    assert original['setup'] == digest(prior/'setup.json') and original['raw'] == digest(prior/'records.npz')
    cfg, panel, recent, loc = trust.inputs(earlier, root/'exp_00471/001_tags')
    history = load(prior/'setup.json')
    assert all(x['value'] == 0 for x in history.pop('observations'))
    assert history == cfg
    state = load(earlier/'setup.json')
    assert state['torch'] == str(torch.__version__) and state['numpy'] == np.__version__
    assert '4090' in state['device'] and torch.cuda.get_device_name() == state['device']
    assert all(digest(HERE/(k+'.py')) == v for k, v in state['code'].items())
    assert load(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    source = root/'exp_00257/001_corpus'
    dense = root/'exp_00258/001_dense'
    assert digest(source/'verified.json') == state['f257']
    assert digest(source/'setup.json') == load(source/'verified.json')['setup']
    assert digest(cache/'manifest.json') == load(source/'setup.json')['manifest']
    assert digest(source/'train.bin') == load(source/'verified.json')['splits']['train']['sha']
    assert digest(dense/'verified.json') == state['f258']
    assert digest(dense/'terminal.pt') == load(dense/'verified.json')['training']['weights']
    before = root/'exp_00457/001_reindex'
    assert digest(before/'verified.json') == state['f457']
    assert digest(before/'setup.json') == load(before/'verified.json')['setup']
    paths = [root/x for x in ('exp_00354/001_relative/Split.pt', 'exp_00396/001_stableforecast/Practice.pt',
                             'exp_00411/001_pairpractice/Pair.pt')]
    paths += [root/'exp_00442/001_lifespan'/(writer('Bookends', g)+'.pt') for g in range(3, 6)]
    assert [digest(x) for x in paths] == state['weights']
    checked = load(out/'sources.json')
    assert checked['raw'] == digest(out/'selection.npz')
    assert checked['code'] == digest(HERE/'delayread_data.py')
    cfg.update(parent_plan=cfg['spec_sha256'], spec_sha256=digest(SPEC), f483=F483, selection=digest(out/'sources.json'), device=state['device'],
               torch=state['torch'], weights=state['weights'], reader=state['reader'])
    cfg['code'].update(state['code'])
    cfg['code'].update({k: digest(HERE/(k+'.py')) for k in CODE})
    with np.load(earlier/'records.npz') as z:
        fields = ('df', 'letters', 'text', 'loc', 'source', 'archive', 'Rare8Tags')
        test = {k: z[k] for k in fields}
    eq(test['df'], old.tags.frequency(stream(source, 'train')[:65536*64].reshape(65536, 64)))
    return cfg, test, (panel, recent, loc, original), dense, paths, load(before/'setup.json')['states']


def reference(cfg, a, proof, price):
    panel, recent, loc, original = proof
    raw, metrics = trust.study(cfg, panel, recent, loc)
    assert all(metrics[k] == original[k] for k in ('rows', 'changes', 'decision', 'ci'))
    eq(a['Rare8Tags'], old.tags.addresses(a['source'], a['letters'], a['df'], True)['Rare8'])
    for k in ('Present', 'Missing'):
        task.ranking.rank(a, 'Rare8', k)
        eq(a[k+'Rare8List'], panel[k]['IDs'])
        index = np.arange(31, -1, -1)
        _, seen, future = np.split(a['text'][index], [64, 96], axis=1)
        chosen = a['archive'][panel[k]['Slot'][index]]
        exposed = a['archive'][panel[k]['IDs'][index, 0]]
        eq(trust.bits(price(exposed, seen)), panel[k]['Seen'][index, 0])
        eq(trust.bits(price(np.hstack((chosen, seen)), future)), panel[k]['Future'][index])
        eq(trust.bits(price(seen, future)), recent[index])
    assert (raw['PresentSlot'] == loc).sum() == (raw['PresentIDs'] == loc[:, None]).sum() == 1969
    assert raw['MissingSoftHigh'].sum() == 201 and raw['MissingSelectiveHigh'].sum() == 31
    cfg['reproduced'] = {k: v for k, v in metrics['rows'].items() if k.endswith(task.POLICIES)}


def prepare(out, old_panel, paths, states, price):
    known = data.Unique(set(map(bytes, old_panel['text'][:, 64:96])))
    ready, controls = {}, {}
    with np.load(out/'selection.npz') as z:
        for p in ('0', '1'):
            group = ('window', 'source', 'loc', 'age', 'story')
            a = {k: z[p+k] for k in group}
            eq(a['window'][:, :64], a['source'][a['loc']])
            eq(a['age'][a['loc']], np.arange(data.N) % 6)
            eq(a['loc']//data.B, np.arange(data.N)//data.Q)
            for x in a['window']:
                four = ngrams(x[:64], 4)
                assert known.accept(x)
                assert all(not four.intersection(ngrams(x[64+g:96+g], 4)) for g in data.GAPS)
            other = np.delete(a['source'], a['loc'], axis=0)
            assert len(other) == 1024 and all(known.accept(x) for x in other)
            a.update({k: old_panel[k] for k in ('df', 'letters')})
            old.archive(a, paths, states)
            task.prepare(a)
            controls[p] = task.qualify(a, price)
            ready[p] = a
    return ready, controls


@torch.no_grad()
def main(mode, cache, out, root):
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.10)
    check, replay = mode == 'preflight', mode == 'verify'
    start = time.monotonic()
    cfg, a, proof, dense, paths, states = archives(out, root, cache)
    lm = reader('Dense', dense, None, None).requires_grad_(False)
    assert frozen(lm) == cfg['reader']
    def price(x, y):
        return ref.price(lm, x, y)

    trust.tests()
    verdict.controls()
    reference(cfg, a, proof, price)
    ready, cfg['controls'] = prepare(out, a, paths, states, price)
    raw = {p+k: v for p in ready for k, v in ready[p].items()}
    cfg['inputs'] = {k: fingerprint(v) for k, v in raw.items()}
    file = out/'setup.json'
    assert frozen(lm) == cfg['reader']
    if check:
        for p in ready:
            for g in data.GAPS:
                x = data.windows(ready[p]['window'][:32], g)
                for y in (x, x[:, :96], x[:, 64:]):
                    ref.causal(lm, y)
        cfg['observations'] = observations(SPEC, dict(
            sources=(0, 2), leakage=(0, 6144), prior=(0, 3072), readable=(0, 48),
            useful=(0, 8), interventions=(0, 3), outcomes=(0, 2)))
        write(file, cfg)
        print('Both panels qualified', flush=True)
        return
    saved = load(file)
    assert all(v['value'] == 0 for v in saved.pop('observations')) and cfg == saved
    begin = time.monotonic()
    reports = {}
    for p, group in ready.items():
        stats, active = {}, {}
        for g in data.GAPS:
            b = task.query(group, g)
            task.direct(group, b, price)
            if g == 0:
                for k, v in b.items():
                    if k != 'vocab':
                        eq(v, group['Ref'+k])
            row = task.assess(group, b, price, (cfg['old'], cfg['cut']))
            print('Panel', p, 'gap', g, row['routes'], flush=True)
            stats[str(g)], active[g] = row, b
            raw.update({p+'G'+str(g)+'_'+k: v for k, v in b.items() if k != 'vocab'})
        ci = verdict.bootstrap(active, 4865+int(p))
        reports[p] = dict(rows=stats, intervals=ci, decision=verdict.decisions(ci))
    done = time.monotonic()
    assert frozen(lm) == cfg['reader'] and all(fingerprint(raw[k]) == v for k, v in cfg['inputs'].items())
    summary = dict(panels=reports, decision=verdict.combine([v['decision'] for v in reports.values()]),
                   setup=digest(file), raw=store(out, 'records', raw, replay)[0])
    if replay:
        assert summary == load(out/'scores.json')
    else:
        write(out/'resources.json', dict(controls=begin-start, score=done-begin, peak=torch.cuda.max_memory_reserved()))
    write(out/('verified.json' if replay else 'scores.json'), summary)
    print(summary['decision'])


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('preflight', 'run', 'verify')
    main(sys.argv[1], *map(Path, sys.argv[2:]))
