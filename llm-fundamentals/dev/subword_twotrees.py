"""F416. Vary index layout on the live F389 banks, keeping F395's two-view reader."""
from pathlib import Path
import sys

import numpy as np
import torch

import hedge_probe
import subword_streambank as prior
import twotrees_index as tree
import twotrees_probe as evaluation
from subword_common import HERE, bind, digest, fingerprint, load, observations, write
from subword_countwords import store

SPEC = HERE.parent / 'tasks/00404-subword-twotrees.json'
CODE = sorted(set(prior.CODE) | {'hedge_probe', 'subword_countwords', 'subword_twotrees',
                                'twotrees_index', 'twotrees_probe', 'test_subword_twotrees', 'audit416'})
# Keep just the sources needed for replay. All model and corpus inputs are pinned locally.
PINS = {
    258: ('dense', '01a94285bab0d4ca75a999bf79d4ecc4a68f366086064fe7dd3fef2bf58b2fa4'),
    370: ('offset', 'b0c4504494c7837de418d631fdb7617a1458871874a828d34daeec27c1e62b4c'),
    376: ('width', '18d51bb2dc0fd2c12248ef41e913508128ad30ad47e125badca3229b66718d0a'),
    386: ('confirm', '879bf2f82a379ea64bd62047551407f6908c31fbf7bf0cbc51a38d29ec3b8593'),
    389: ('streambank', 'be8d1da817f13b7bafc06e9946dc2c586299d282b6e872567ec037099bc2cdc3'),
    395: ('streammix', 'c625ffc35f62a934ffa6fdb6309426837f4237dc003eb87e98b4a9cf2bb634ba'),
}
eq = np.testing.assert_array_equal
clock, panel = prior.clock, prior.panel
language = prior.width.prior.old


def inputs(root):
    cfg = bind(root/'exp_00257/001_corpus', SPEC, CODE)
    paths, settings = {}, {}
    for i, (tag, pin) in PINS.items():
        p = paths[i] = root/f'exp_{i:05d}'/('001_'+tag)
        assert digest(p/'verified.json') == pin
        cfg['f'+str(i)] = pin
        saved = load(p/'verified.json')
        setup = settings[i] = load(p/'setup.json')
        assert saved == load(p/'scores.json')
        if i != 395:
            assert setup['f257'] == cfg['f257']
        if i == 258:
            saved = saved['training']
            assert digest(p/'terminal.pt') == saved['weights']
        assert digest(p/'setup.json') == saved['setup']
        if i == 370:
            assert digest(p/'Random-4096.pt') == saved['training']['hashes']['Random-4096']
        if i in (376, 386):
            assert digest(p/'source.json') == setup['source']
            assert digest(p/'panel.npz') == load(p/'source.json')['panel']
        if i in (389, 395):
            for k, h in saved['raw'].items():
                assert digest(p/(k+'.npz')) == h
            for k, h in setup['code'].items():
                assert digest(HERE/(k+'.py')) == h
    assert settings[395]['pins']['389'] == cfg['f389']
    assert settings[389]['f386'] == cfg['f386'] and settings[376]['f370'] == cfg['f370']
    assert settings[389]['rules'] == settings[386]['rules']
    lm = language.reader.reader('Dense', paths[258], None, None).eval().requires_grad_(False)
    state = torch.load(paths[370]/'Random-4096.pt', weights_only=True, map_location='cpu')
    model = prior.width.model.fresh(state)
    model.load_state_dict(state)
    model.cuda().eval().requires_grad_(False)
    cfg['frozen'] = language.old.frozen((lm, model))
    assert cfg['frozen'] == settings[389]['frozen'][:2] == settings[376]['frozen']
    cfg['rules'] = dict(Two=settings[389]['rules']['Two'])
    assert not any(p.requires_grad for m in (lm, model) for p in m.parameters())
    return paths, cfg, lm, model


def pilot(p, lm):
    # F389 ran a separate 256-story pilot across the same three offsets.
    active = panel.sources(p, True)[0]
    assert active.shape == (256, 288)
    truth = active[:, 256:]
    suffix = active[:, 160:256]
    base = language.story(lm, suffix, truth)['cost']
    scores = []
    for gap in panel.GAPS:
        past = active[:, 96-gap:160-gap]
        located = language.story(lm, np.column_stack((past, suffix)), truth)['cost']
        scores.append(located.mean())
    old = load(p[389]/'setup.json')['pilot']
    assert np.allclose(base.mean(), old['suffix'], rtol=0, atol=1.e-12)
    np.testing.assert_allclose(scores, old['located'], rtol=0, atol=1.e-12)
    gains = base.mean() - np.asarray(scores)
    assert gains.min() >= .02
    return gains.tolist()


def exhaustive(keys, trees):
    bank = keys[:16]
    expected = prior.width.index.scan(keys, bank)
    eq(expected[:, 0], np.arange(16))
    for layout in trees.values():
        u = prior.width.index.unit(bank)
        _, visits = tree.descend(u, layout, (8192,) * 13)
        eq(np.sort(visits), np.tile(np.arange(tree.SIZE), (len(bank), 1)))
        ids = tree.finalists(keys, u, visits)
        eq(ids, expected)
        assert not (ids[:, 0] == np.roll(np.arange(16), 1)).any()


def future_check(lm, context, target, base):
    inputs = np.column_stack((context[:32], target[:32, :-1]))
    inputs[:, len(context[0]):] = (inputs[:, len(context[0]):] + 1) % 10000
    payload = prior.width.old.gpu
    changed = language.scoring.predict(lm, None, None, payload(inputs), payload(target[:32]))['cost']
    eq(changed[:, 0], base[:32, 0])
    assert not np.array_equal(changed[:, 1:], base[:32, 1:])


def emit(choices, reference):
    fields = dict(reference=reference)
    for arm, item in choices.items():
        fields.update({arm+'-'+k: v for k, v in item.items()})
    return fields


def search_bank(keys, vectors, trees, banks, arm):
    routes = [tree.search(keys[bank], index, query, arm)
              for bank, index, query in zip(banks, trees, np.split(vectors, 2), strict=True)]
    return [np.vstack(x) for x in zip(*routes, strict=True)]


def wave(panel_data, meta, frame, r, w, models, rules, prev, timing, save, check):
    active, fill = panel_data
    lm, model = models
    common = timing['common'] = {}
    name = f'r{r}-w{w}'
    if check:
        frame = dict(frame, query=frame['query'][:, :32].copy())
    x, q = clock('materialize', common, panel.materialize, active, fill, meta, frame, r)
    banks = frame['bank']
    layout = dict(bank=banks, query=np.zeros_like(frame['query']))
    keys = clock('keys', common, prior.encode, model, x)
    vectors = clock('query', common, prior.encode, model, q)
    trees = []
    for b, bank in enumerate(banks):
        trees.append({k: clock(k+str(b), common, tree.build, keys[bank], k, b) for k in tree.KINDS})
    if check:
        exhaustive(keys[banks[0]], trees[0])
    choices = {}
    for arm in tree.ARMS:
        t = timing[arm] = {}
        nodes, leaf, ranked = clock('search', t, search_bank, keys, vectors, trees, banks, arm)
        if check and arm != 'Grouped':
            continue
        # Only the local placements, text, keys and two real prices are available.
        final = ranked.reshape(2, -1, 4)
        selected, ref = prior.prior.price(lm, x, q, layout, final, 2, 'Two', rules, t, check)
        if arm == 'Grouped':
            reference = ref
            original_nodes = nodes
        else:
            eq(ref, reference)
        selected['winner'] = ranked[np.arange(len(q)), selected['rank']]
        choices[arm] = dict(**selected, ranked=ranked, leaf=leaf, paths=np.array(fingerprint(nodes)))
    if not check:
        save(name+'-choices', emit(choices, reference))
    # Reveal future words only now. Both views consume identical previous targets.
    target = active[frame['query'].ravel(), 256:]
    reads = dict(suffix=clock('suffix', common, language.story, lm, q, target)['cost'])
    for arm, selected in choices.items():
        t = timing[arm]
        with prior.width.tree.charge(t, 'pack'):
            winner = selected['winner'].reshape(2, -1)
            ids = np.take_along_axis(banks, winner, axis=1).ravel()
            context = np.column_stack((x[ids], q))
        full = reads[arm+'-full'] = clock('read', t, language.story, lm, context, target)['cost']
        mix, weights = clock('mix', t, hedge_probe.mix, reads['suffix'], full, selected['accepted'], 'Soft')
        reads[arm+'-mix'] = mix
        if check:
            future_check(lm, context, target, full)
            eq(weights[:, 0], np.where(selected['accepted'], .75, .0625))
            delta = full.copy()
            delta[:, 1:] += 1.
            eq(hedge_probe.mix(reads['suffix'], delta, selected['accepted'], 'Soft')[0][:, 0], mix[:, 0])
    if not check:
        save(name+'-reads', reads)
    # F389 references are checks, never candidate lists or reader inputs.
    with np.load(prev/(name+'-choices.npz')) as z:
        width = len(q)//2
        sel = np.r_[0:width, len(z['query'][0]):len(z['query'][0])+width]
        eq(q, active[z['query'][:, :width].ravel(), 160:256])
        eq(keys, z['keys'])
        eq(vectors, z['q'][sel])
        eq(reference, z['reference'][sel])
        for b, index in enumerate(trees):
            eq(index['Grouped'][0], z['layout'][b])
            eq(index['Grouped'][1], z['summary'][b])
        eq(original_nodes, np.vstack(z['W64-path'][:, :width]))
        eq(choices['Grouped']['leaf'], np.vstack(z['W64-leaf'][:, :width]))
        eq(choices['Grouped']['ranked'], np.vstack(z['tree'][:, :width]))
        for k in ('observed', 'accepted', 'features', 'score', 'rank'):
            eq(choices['Grouped'][k], z['Two-'+k][sel])
    with np.load(prev/(name+'-reads.npz')) as z:
        eq(reads['suffix'], z['suffix'][sel])
        eq(reads['Grouped-full'], z['Two-forced'][sel])
    if check:
        return
    dup = {arm: int((np.diff(np.sort(v['leaf']), axis=1) == 0).sum()) for arm, v in choices.items()}
    return evaluation.paired(frame, r, meta, choices, reads), dup


def qualify(paths, cfg, lm, model, data):
    meta, frames = panel.schedule(False)
    prior.audit.verify_schedule(meta, frames, *data, False)
    for frame in frames:
        addr, yes, _ = panel.visibility(frame, 3840)
        delay = meta[frame['query'].ravel()[yes], 2]
        age = tree.SIZE - 1 - addr[yes]
        assert np.all((age >= 6144) == (delay == 2))
    gains = pilot(paths, lm)
    wave(data, meta, frames[0], 0, 0, (lm, model), cfg['rules'], paths[389], {}, None, True)
    from test_subword_twotrees import Controls
    c = Controls()
    c.test_budget()
    c.test_boundary()
    c.test_duplicate()
    c.test_identical()
    counts = dict(sources=2, paired=11520, replay=64, opportunity=768, exhaustive=48,
                  causal=32, budget=4, ties=2, thresholds=8)
    cfg.update(pilot=gains, observations=observations(SPEC, {k: (0, n) for k, n in counts.items()}))
    print('Matched F389 prices and route. Supplied pilot savings', gains, flush=True)


@torch.no_grad()
def main(mode, out, root):
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.12)
    paths, cfg, lm, model = inputs(root)
    data = panel.sources(paths, False)[:2]
    setup = out/'setup.json'
    out.mkdir(parents=True, exist_ok=True)
    if mode == 'preflight':
        qualify(paths, cfg, lm, model, data)
        assert language.old.frozen((lm, model)) == cfg['frozen']
        return write(setup, cfg)
    saved = load(setup)
    assert saved.pop('pilot') and all(x['value'] == 0 for x in saved.pop('observations')) and saved == cfg
    verify = mode == 'verify'
    raw, rows, times = {}, [], []
    duplicates = dict.fromkeys(tree.ARMS, 0)

    def save(name, fields):
        raw[name] = store(out, name, fields, verify)[0]

    for r in range(3):
        meta, frames = panel.schedule(False)
        for w, frame in enumerate(frames):
            t = {}
            values, dup = wave(data, meta, frame, r, w, (lm, model), cfg['rules'], paths[389], t, save, False)
            times.append(t)
            rows.append(values)
            for arm, work in dup.items():
                duplicates[arm] += work
            print('Rotation', r, 'wave', w, 'paired questions', len(values['story']), flush=True)
        assert language.old.frozen((lm, model)) == cfg['frozen']
    table = evaluation.order(rows)
    save('table', table)
    with np.load(paths[395]/'views.npz') as z:
        for j, support in enumerate(['present', 'missing']):
            eq(table['Grouped-'+support], (z['suffix'][:, j]-z['TreeSoft'][:, j]).mean(-1))
    result = evaluation.summarize(table, duplicates)
    result.update(raw=raw, setup=digest(setup))
    if verify:
        assert result == load(out/'scores.json')
    else:
        write(out/'timings.json', times)
    write(out/('verified.json' if verify else 'scores.json'), result)
    print('Dual and Grouped verdicts', result['decision'], result['secondary'], flush=True)


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('preflight', 'run', 'verify') and len(sys.argv) == 5
    main(sys.argv[1], *map(Path, sys.argv[2:4]))
