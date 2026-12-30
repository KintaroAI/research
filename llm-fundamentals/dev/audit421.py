"""F421. Independent CPU check of paired edits, temporal ordering, beam paths and decisions."""
from pathlib import Path
import sys
import numpy as np
import torch

import audit370
import audit386
import audit416
from audit257 import load, digest
from audit329 import arrays

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00409-subword-timeread.json'
eq = np.testing.assert_array_equal
near = audit386.near
ARMS = ('Grouped', 'Time', 'Dual', 'Shuffle')


def validate(out, data):
    settings = load(out/'setup.json')
    report = load(out/'verified.json')
    assert report == load(out/'scores.json') and report['setup'] == digest(out/'setup.json')
    assert settings['spec_sha256'] == digest(SPEC)
    assert load(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    for k, h in settings['code'].items():
        assert digest(HERE/(k+'.py')) == h
    for k, h in report['raw'].items():
        assert digest(out/(k+'.npz')) == h
    for tag, name in [('400', 'backtrack'), ('407', 'fallback'), ('413', 'freshnames'), ('416', 'twotrees')]:
        p = data/('exp_00'+tag)/('001_'+name)
        assert digest(p/'verified.json') == settings['f'+tag]
        for k, h in load(p/'verified.json')['raw'].items():
            assert digest(p/(k+'.npz')) == h
    tree = load(data/'exp_00416/001_twotrees/setup.json')
    assert tree['rules']['Two'] == settings['rule']
    source = data/'exp_00370/001_offset'
    assert digest(source/'verified.json') == tree['f370']
    assert digest(source/'Random-4096.pt') == load(source/'verified.json')['training']['hashes']['Random-4096']
    model = torch.load(source/'Random-4096.pt', weights_only=True, map_location='cpu')
    return report, settings['rule'], {k: v.numpy() for k,v in model.items()}


def bank(tag, data, packet):
    if tag == '400':
        contexts = arrays(data/'exp_00325/001_suffix/panel.npz')['context'][np.arange(408) % 136 >= 8]
        first = arrays(data/'exp_00386/001_confirm/panel.npz')['fill'][256:256+22656]
        second = arrays(data/'exp_00376/001_width/panel.npz')['fill'][256:256+770]
        filler = np.vstack((first, second))
        base = data/'exp_00400/001_backtrack'
    else:
        base = data/'exp_00413/001_freshnames'
        src = arrays(base/'panel.npz')
        contexts = src['context'][np.arange(216) % 72 >= 8]
        filler = src['fill']
    with np.load(base/'reads.npz') as z:
        for key in ('filler', 'cue', 'address', 'home', 'coins', 'sample', 'Full', 'Suffix', 'Located', 'Recent'):
            eq(z[key], packet[key])
        eq(z['TreeTop'][0], packet['Grouped-top'])
        eq(z['TreeAccept'][0], packet['Grouped-accepted'])
        eq(z['TreeAnchorTime'][0], packet['Grouped-time'])
        eq(z['TreeWalk'][0], packet['Grouped-WalkLong'])
        eq(z['TreeUnrelated'][0], packet['Grouped-FillerLong'])
    difference = contexts[:, 0] != contexts[:, 1]
    eq(difference.sum(1), np.ones(len(contexts)))
    eq(difference.argmax(1), packet['cue'])
    eq(packet['prompt'], contexts[:, 0, 192:])
    home = packet['home']
    eq(np.diff(home, axis=1), np.ones((len(home), 2)))
    eq(packet['text'][home].reshape(len(home), -1), contexts[np.arange(len(home)), packet['coins'], :192])
    eq(packet['text'][packet['filler']], filler[:-2])
    eq(packet['text'][-2:], filler[-2:])
    return contexts


def indexes(keys, x):
    order = np.argsort(x['address'])
    assert keys.shape == (24576, 128)
    grouped = x['layout'], audit416.nodes(keys, x['layout'])
    eq(grouped[1], x['terms'])
    first = order.reshape(-1, 3)
    shuffled = np.arange(24576).reshape(-1, 3)
    return grouped, (first, audit416.nodes(keys, first)), (shuffled, audit416.nodes(keys, shuffled))


def route(a, tag, layout, keys, asked):
    grouped, time, shuffle = layout
    k = tag+'-'
    if tag in ('Grouped', 'Time'):
        path, visits = audit416.route(asked, grouped if tag == 'Grouped' else time, False, False)
    else:
        p, q = audit416.route(asked, grouped, True, True)
        u, v = audit416.route(asked, time if tag == 'Dual' else shuffle, True, False)
        path, visits = np.column_stack((p, u)), np.column_stack((q, v))
    assert path.shape[1] == 1022 and visits.shape[1] == 192
    eq(path, a[k+'path'])
    eq(visits, a[k+'leaf'])
    for i, (leaf, query) in enumerate(zip(visits, asked, strict=True)):
        ids = np.unique(leaf)
        value = (query * keys[ids]).sum(1)
        eq(ids[np.argsort(-value, kind='stable')[:4]], a[k+'ranked'][i])
    eq(a['address'][a[k+'ranked'][:, :2]], a[k+'top'])


def win(x):
    return np.all(np.diff(x, axis=2).squeeze(-1)*[-1, 1] > 0, axis=1)


def inspect(data, tag, x, rules, model, record):
    text = bank(tag, data, x)
    keys = audit370.compare_key(model, x['text'][x['address']], x['keys'])
    q = audit370.compare_key(model, x['prompt'], x['query'])
    layout = indexes(keys, x)
    band = x['cue']//64
    n = len(text)
    target = x['home'][np.arange(n), band]

    def count(mask):
        return np.bincount(band, weights=mask, minlength=3)[::-1].astype(int)

    for control in ('Full', 'Suffix', 'Located', 'Recent'):
        eq(count(win(x[control])), record['controls'][control])
    rows = dict(band=band, recent=win(x['Recent']))
    for arm in ARMS:
        k = arm+'-'
        stats = record['methods'][arm]
        route(x, arm, layout, keys, q)
        rank, features = audit386.price_inputs(x[k+'observed'], x[k+'reference'])
        eq(rank, x[k+'rank'])
        near(features, x[k+'features'])
        score = audit386.apply(features, rules)
        near(score, x[k+'score'])
        accepted = score > rules['threshold']
        eq(accepted, x[k+'accepted'])
        anchor = x[k+'top'][np.arange(n), rank]
        eq(anchor, x[k+'time'])
        count_seen = x['address'][x[k+'leaf']]
        eq(count((count_seen == target[:, None]).any(1)), stats['visited'])
        eq(count((x[k+'top'] == target[:, None]).any(1)), stats['priced'])
        eq(count(anchor == target), stats['anchor'])
        eq(count((anchor[:, None] == x['home']).any(1)), stats['sameStory'])
        eq(count(accepted), stats['accepted'])
        assert stats['padded'] == (anchor < 2).sum()
        assert stats['duplicates'] == sum(192-len(set(row)) for row in count_seen)
        for form in ('Walk', 'Filler'):
            path = x[k+form+'Path']
            if form == 'Walk':
                eq(path, anchor[:, None] + [-2, -1, 0])
            else:
                eq(path[:, -1], anchor)
                assert np.isin(path[:, :2], x['filler']).all()
                assert (np.diff(np.sort(path, axis=1), axis=1) > 0).all()
            visible = (path == target[:, None]).any(1)
            long = x[k+form+'Long']
            eq(long[~visible, 0], long[~visible, 1])
            w = np.where(accepted, 12, 1)[:, None, None]
            mix = w * np.exp2(long) + (16-w) * np.exp2(x['Recent'])
            near(np.log2(mix) - 4, x[k+form])
            rows[k+form] = good = win(mix)
            eq(count(visible), stats[form]['found'])
            eq(count(good), stats[form]['wins'])
            assert not (good & (band < 2) & ~visible).any()
            assert stats[form]['retained'] == (rows['recent'] & good).sum()
    return rows


def recount(report, panels):
    both = {k: np.concatenate([p[k] for p in panels]) for k in panels[0]}
    for key in report['wins']:
        assert report['wins'][key] == both[key].sum()
        assert report['retained'][key] == (both[key] & both['recent']).sum()
    assert both['recent'].sum() == 175
    for label, result in report['effects'].items():
        first, second = label.split('-')
        a = first+'-Walk'
        b = first+'-Filler' if second == 'Filler' else second+'-Walk'
        rng = np.random.default_rng(4211)
        totals = np.zeros(5000)
        for p in panels:
            for j in [0, 1]:
                use = p['band'] == j
                delta = p[a][use].astype('i4') - p[b][use]
                totals += delta[rng.integers(len(delta), size=(5000, len(delta)))].sum(1)
        older = both['band'] < 2
        assert older.sum() == 384
        effects = both[a][older].astype('i4') - both[b][older]
        near(result['mean'], effects.mean())
        near(result['ci'], np.percentile(totals/384, [2.5, 97.5]))
        assert result['gained'] == (effects == 1).sum() and result['lost'] == (effects == -1).sum()
    for name in ARMS:
        size = 13729280 if name in ('Time', 'Grouped') else 18021376
        assert report['costs'][name] == dict(store=size+24576*4+256, node=1022, record=192,
                                            pricing=920, recent=160, walk=288, logical=1368)
    for tag, compare, key, limit in [('Dual', 'Grouped', 'decision', .03),
                                     ('Grouped', 'Filler', 'secondary', .05)]:
        v = report['effects'][tag+'-'+compare]
        ok = report['retained'][tag+'-Walk'] >= 167 and v['mean'] >= limit
        clear = v['ci'][0] > 0
        if key == 'decision':
            c = report['effects']['Dual-Shuffle']
            ok = ok and c['mean'] > 0
            clear = clear and c['ci'][0] > 0
        assert report[key] == ('negative' if not ok else 'success' if clear else 'inconclusive')


def main(out, data):
    report, rule, model = validate(out, data)
    records = [inspect(data, tag, arrays(out/(tag+'.npz')), rule, model, report['panels'][tag])
               for tag in ('400', '413')]
    recount(report, records)
    print('CPU routing, price, intervention and paired decisions agree',
          report['decision'], report['secondary'], flush=True)


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 3
    main(*map(Path, sys.argv[1:]))
