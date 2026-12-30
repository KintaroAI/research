"""F421. Search by time, reopen temporal neighbors, or do both on paired name edits."""
from pathlib import Path
import sys

import numpy as np
import torch

import backtrack_probe as walk
import freshnames_probe as panel
import subword_freshnames as prior
import timeread_probe as probe
import twotrees_index as tree
from subword_common import HERE, bind, digest, load, observations, write
from subword_countwords import store

SPEC = HERE.parent/'tasks/00409-subword-timeread.json'
CODE = sorted(set(prior.CODE) | {'twotrees_index', 'test_subword_twotrees', 'twotrees_probe',
                                 'timeread_probe', 'test_subword_timeread', 'audit421', 'subword_timeread'})
PINS = {'400': ('backtrack', '10e2738806e356de867ff7ba2e5821327e5397f49b68d6c5aaadbe6e539ac949'),
        '407': ('fallback', 'ed3b45d92e3b898ffbb04b8415b80fbd90eedf60a202c51f621ca4a0d5960219'),
        '413': ('freshnames', '870f9092c6b0be03ceecfe3870ccb5611adafd2adf7db63776e077e7696ac284'),
        '416': ('twotrees', '96d2dced4e4af85e9838209938d6a6794f3f501b05190dfaf51c8d5cea309405')}
eq = np.testing.assert_array_equal
old = prior.source
clock = old.confirm.clock
frozen = old.ref.old.frozen


def inputs(root):
    cfg = bind(root/'exp_00257/001_corpus', SPEC, CODE)
    paths = {}
    for i, (name, pin) in PINS.items():
        folder = paths[i] = root/('exp_00'+i)/('001_'+name)
        cfg['f'+i] = digest(folder/'verified.json')
        assert cfg['f'+i] == pin
        result = load(folder/'verified.json')
        assert result == load(folder/'scores.json') and result['setup'] == digest(folder/'setup.json')
        for k, h in result['raw'].items():
            assert digest(folder/(k+'.npz')) == h
        for k, h in load(folder/'setup.json')['code'].items():
            assert digest(HERE/(k+'.py')) == h
    base, lm, model, _, rules, _, _, a, labels, cue, backgrounds, layout = old.inputs(root)
    first = load(paths['400']/'setup.json')
    assert first.pop('observations') and first == base
    second, _, _, _, after, _, b, answers, fills, positions, places = prior.inputs(paths['413'], root, False)
    check = load(paths['413']/'setup.json')
    assert check.pop('pilot') and check.pop('observations') and check == second
    trees = load(paths['416']/'setup.json')
    assert rules == after and rules['Two'] == trees['rules']['Two']
    assert frozen((lm, model)) == base['frozen'] == second['frozen'] == trees['frozen']
    assert not any(p.requires_grad for m in (lm, model) for p in m.parameters())
    cfg.update(frozen=base['frozen'], rule=rules['Two'])
    data = {'400': (a, labels, cue, backgrounds, layout),
            '413': (b, answers, positions, fills, places)}
    return paths, cfg, lm, model, data


def price(lm, records, q, ranked, rule):
    # As in F400, give only two exact records and the 96 visible query IDs
    # to the scoring policy. Supply the reference costs for independent audit.
    ids = ranked[:, :2]
    observed = old.ref.price(lm, records[ids].reshape(-1, 64), np.repeat(q, 2, axis=0))
    observed = observed.reshape(len(q), 2, 96)
    ref = old.confirm.prior.prior.reference_cost(lm, q)
    winner, features = old.confirm.probe.prior.signals(observed, ref)
    decision = old.confirm.probe.select('Two', features, {'Two': rule})
    return dict(rank=winner, features=features, observed=observed, reference=ref, **decision)


def choose(lm, model, bank, address, q, rule, timing, methods):
    # Physical addresses are independent of chronology. The Time placement
    # sorts keys by observed arrival. Shuffle keeps the random physical layout.
    common = timing['common'] = {}
    x = bank[address]
    keys = clock('keys', common, old.width.encode, model, x)
    vectors = clock('query', common, old.width.encode, model, np.vstack([q, q[:128]]))[:len(q)]
    trees = {'Grouped': clock('Grouped', common, tree.build, keys, 'Grouped', 0),
             'Time': clock('Time', common, probe.chronological, keys, address),
             'Random': clock('Random', common, tree.build, keys, 'Time', 0)}
    eq(address[trees['Time'][0]].ravel(), np.arange(tree.SIZE))
    eq(trees['Random'][0].ravel(), np.arange(tree.SIZE))
    out = dict(keys=keys, query=vectors, layout=trees['Grouped'][0], terms=trees['Grouped'][1])
    for name in methods:
        t = timing[name] = {}
        nodes, leaf, ranked = clock('search', t, tree.search, keys, trees, vectors, name)
        d = clock('price', t, price, lm, x, q, ranked, rule)
        top = address[ranked[:, :2]]
        selected = top[np.arange(len(q)), d['rank']]
        d.update(path=nodes, leaf=leaf, ranked=ranked, top=top, time=selected)
        out.update({name+'-'+k: v for k,v in d.items()})
    return out


def blit(bank, pairs, path, layout):
    return panel.intervention(bank, path, pairs, layout['home'])


def qualify(bank, pairs, y, layout, anchors, cue, lm, refs):
    n = len(cue)
    assert n in (384, 192)
    assert pairs.shape == (n, 2, 288) and y.shape == (n, 2)
    eq(np.sort(layout['address']), np.arange(tree.SIZE))
    eq(np.sort(np.r_[layout['home'].ravel(), layout['filler']]), np.arange(tree.SIZE))
    eq((pairs[:, 0] != pairs[:, 1]).sum(1), np.ones(n))
    eq((pairs[:, 0] != pairs[:, 1]).argmax(1), cue)
    eq(np.bincount(cue//64), [n//3]*3)
    known = walk.paths(anchors, layout['sample'])
    eq(known['Walk'], layout['home'])
    full = blit(bank, pairs, known['Walk'], layout)
    eq(full, pairs)
    eq(old.ref.names(lm, full.reshape(-1, 288), y), refs['Full'])
    changed = blit(bank, pairs, known['Unrelated'], layout)
    eq(changed[cue < 128, 0], changed[cue < 128, 1])
    logits = old.ref.names(lm, changed.reshape(-1, 288), y)
    eq(logits[cue < 128, 0], logits[cue < 128, 1])
    assert not probe.previous.win(logits)[cue < 128].any()


def scores(lm, prompt, y, short, use):
    logits = old.ref.names(lm, prompt.reshape(-1, 288), y)
    return logits, probe.previous.combine(logits, short, np.repeat(use[:, None], 2, axis=1), 'Soft')


def experiment(label, source, models, rule, paths, timing, pilot):
    lm, model = models
    pairs, y, cue, bg, layout = source
    # All retrieval choices are completed before exposing targets or the longer fallback.
    bank = (walk if label == '400' else panel).placement(layout, pairs, bg, 0)
    arms = ('Grouped',) if pilot else tree.ARMS
    q = pairs[:, 0, -96:].copy()
    result = choose(lm, model, bank, layout['address'], q, rule, timing, arms)
    recent = clock('recent', timing['common'], old.ref.names, lm, pairs[:, :, -160:].reshape(-1, 160), y)
    refs = prior.controls(lm, pairs, y, cue)
    eq(recent, refs['Recent'])
    result.update(**refs, **layout, cue=cue, text=bank, prompt=q)
    if pilot:
        qualify(bank, pairs, y, layout, layout['home'][:, 2], cue, lm, refs)
    rows = np.arange(len(pairs))
    target = layout['home'][rows, cue//64]
    for method in arms:
        k = method+'-'
        selected = result[k+'time']
        choices = walk.paths(selected, layout['sample'])
        for form, field in (('Walk', 'Walk'), ('Filler', 'Unrelated')):
            path = choices[field]
            with old.width.tree.charge(timing[method], form+'Fetch'):
                prompt = blit(bank, pairs, path, layout)
            found = (path == target[:, None]).any(1)
            eq((prompt[:, 0] != prompt[:, 1]).sum(1), found)
            eq(prompt[rows, layout['coins'], :-96], bank[path].reshape(len(rows), -1))
            logits, mix = clock(form+'Read', timing[method], scores, lm, prompt, y, recent, result[k+'accepted'])
            eq(logits[~found, 0], logits[~found, 1])
            result[k+form+'Path'] = path
            result[k+form+'Long'] = logits
            result[k+form] = mix
    with np.load(paths[label]/'reads.npz') as z:
        for key in [*layout, 'cue', *refs]:
            eq(result[key], z[key])
        for key, field in [('top', 'Top'), ('time', 'AnchorTime'), ('accepted', 'Accept'),
                           ('features', 'features'), ('score', 'score'), ('observed', 'observed'),
                           ('rank', 'rank'), ('WalkLong', 'Walk'), ('FillerLong', 'Unrelated')]:
            eq(result['Grouped-'+key], z['Tree'+field][0])
    if label == '400':
        with np.load(paths['407']/'predictions.npz') as z:
            eq(result['Grouped-Walk'], z['400-Tree-Walk-160-Soft-fixed'])
            eq(result['Grouped-Filler'], z['400-Tree-Unrelated-160-Soft-fixed'])
    count = [int(probe.previous.win(result[key]).sum())
             for key in ('Recent', 'Full', 'Located', 'Suffix', 'Grouped-Walk')]
    eq(count, [116, 296, 329, 0, 163] if label == '400' else [59, 151, 164, 0, 82])
    print('Reproduced F'+label, count, flush=True)
    return result


@torch.no_grad()
def main(mode, out, root):
    torch.set_float32_matmul_precision('highest')
    paths, cfg, lm, model, data = inputs(root)
    setup = out/'setup.json'
    out.mkdir(exist_ok=True, parents=True)
    pilot = mode == 'preflight'
    if not pilot:
        before = load(setup)
        assert all(x['value'] == 0 for x in before.pop('observations')) and before == cfg
    timings, packets = {}, {}
    for label in probe.PANELS:
        timings[label] = {}
        packets[label] = experiment(label, data[label], (lm, model), cfg['rule'], paths, timings[label], pilot)
    assert frozen((lm, model)) == cfg['frozen']
    if pilot:
        from test_subword_timeread import IndexControls, ReadControls
        a, b = IndexControls(), ReadControls()
        a.test_budget()
        a.test_duplicate()
        a.test_identical()
        b.test_positions()
        b.test_chronology()
        b.test_edit()
        b.test_borders()
        gates = dict(sources=4, pairs=576, baselines=2, path=576, setup=4, cost=8, thresholds=8)
        cfg['observations'] = observations(SPEC, {k: (0, v) for k, v in gates.items()})
        return write(setup, cfg)
    verify = mode == 'verify'
    result = probe.evaluate(packets)
    result.update(setup=digest(setup), raw={k: store(out, k, v, verify)[0] for k, v in packets.items()})
    if verify:
        assert result == load(out/'scores.json')
    else:
        write(out/'timings.json', timings)
    write(out/('verified.json' if verify else 'scores.json'), result)
    print('Dual and neighbor outcomes', result['decision'], result['secondary'], flush=True)


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 4 and sys.argv[1] in ('preflight', 'run', 'verify')
    main(sys.argv[1], *map(Path, sys.argv[2:]))
