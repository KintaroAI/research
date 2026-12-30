"""F416. Independent CPU reconstruction of routes, reader choices and paired intervals."""
import hashlib
from pathlib import Path
import sys

import numpy as np

import audit386
import audit389
from audit257 import digest, load
from audit329 import arrays

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00404-subword-twotrees.json'
eq = np.testing.assert_array_equal
near = audit386.near
ARMS = ('Grouped', 'Time', 'Dual', 'Shuffle')


def validate(out, root):
    result = load(out/'verified.json')
    setup = load(out/'setup.json')
    assert result == load(out/'scores.json') and result['setup'] == digest(out/'setup.json')
    assert setup['spec_sha256'] == digest(SPEC)
    spec = load(SPEC)
    assert spec['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    for gate, data in zip(spec['input']+spec['control']+spec['measurement'], setup['observations'], strict=True):
        assert gate['group'] == data['group'] and gate['metric'] == data['metric'] == 'errors'
        assert data['value'] == gate['limit'] == 0 and data['count'] >= gate['min_count']
    assert min(setup['pilot']) >= .02
    for k, h in setup['code'].items():
        assert digest(HERE/(k+'.py')) == h
    for k, h in result['raw'].items():
        assert digest(out/(k+'.npz')) == h
    paths = [root/'exp_00389/001_streambank', root/'exp_00395/001_streammix']
    for folder, tag in zip(paths, ('f389', 'f395'), strict=True):
        prior = load(folder/'verified.json')
        assert digest(folder/'verified.json') == setup[tag] and prior['setup'] == digest(folder/'setup.json')
        for k, h in prior['raw'].items():
            assert digest(folder/(k+'.npz')) == h
    rule = load(paths[0]/'setup.json')['rules']['Two']
    assert rule == setup['rules']['Two']
    return result, paths, rule


def unit(x):
    x = x.astype('f8')
    return x / np.sqrt((x ** 2).sum(-1, keepdims=True))


def nodes(keys, indices):
    # The mean at each level is the normalized sum of leaf keys.
    eq(np.sort(indices.ravel()), np.arange(24576))
    sums = keys[indices].sum(1)
    values = []
    for d in range(13, 0, -1):
        assert sums.shape == (1 << d, 128)
        values.append(unit(sums).astype('<f2'))
        sums = sums.reshape(-1, 2, 128).sum(1)
    return np.concatenate(values[::-1])


def route(queries, index, split, first):
    address, means = index
    live = np.ones((len(queries), 1), 'i4')
    seen = []
    for d in range(1, 14):
        candidate = np.repeat(live * 2, 2, axis=1)
        candidate[:, 1::2] += 1
        seen.append(candidate)
        budget = 64
        if split:
            budget = {12: 28 + int(first), 13: 32}.get(d, 28)
        score = []
        for i in range(0, len(queries), 32):
            ix = slice(i, i+32)
            score.append((means[candidate[ix]-2] * queries[ix, None]).sum(-1))
        top = np.argsort(-np.vstack(score), axis=1, kind='stable')[:, :budget]
        live = np.take_along_axis(candidate, top, axis=1)
    return np.column_stack(seen), address[live-8192].reshape(len(queries), -1)


def ranking(old, choices, arm):
    paths, leaves, orders = [], [], []
    for b in range(2):
        query = unit(np.split(old['q'], 2)[b])
        keys = unit(old['keys'][old['bank'][b]])
        grouped = old['layout'][b], old['summary'][b]
        if arm == 'Grouped':
            eq(grouped[1], nodes(keys, grouped[0]))
            paths.append(old['W64-path'][b])
            leaves.append(old['W64-leaf'][b])
            orders.append(old['tree'][b])
            continue
        placement = np.arange(len(keys), dtype='i4')
        if arm == 'Shuffle':
            np.random.default_rng(4161+b).shuffle(placement)
        layout = placement.reshape(-1, 3)
        aux = layout, nodes(keys, layout)
        if arm == 'Time':
            path, leaf = route(query, aux, False, False)
        else:
            a, u = route(query, grouped, True, True)
            c, v = route(query, aux, True, False)
            assert a.shape[1] == 512 and c.shape[1] == 510 and u.shape[1] == v.shape[1] == 96
            path = np.column_stack((a, c))
            leaf = np.column_stack((u, v))
        paths.append(path)
        leaves.append(leaf)
        # Independent deduplication before scoring. Unique returns sorted
        # addresses and stable sorting therefore gives the expected tie rule.
        for q, candidates in zip(query, leaf, strict=True):
            ids = np.unique(candidates)
            value = (keys[ids] * q).sum(1)
            orders.append(ids[np.argsort(-value, kind='stable')[:4]])
    path = np.vstack(paths)
    leaf = np.vstack(leaves)
    assert path.shape[1] == 1022 and leaf.shape[1] == 192
    assert choices[arm+'-paths'].item() == hashlib.sha256(np.ascontiguousarray(path)).hexdigest()
    eq(leaf, choices[arm+'-leaf'])
    eq(np.vstack(orders), choices[arm+'-ranked'])
    return int((np.diff(np.sort(leaf), axis=1) == 0).sum())


def wave(source, out, name, meta, rotation, banks, asks, rule, table, dup):
    choices = arrays(out/(name+'-choices.npz'))
    reads = arrays(out/(name+'-reads.npz'))
    with np.load(source/(name+'-choices.npz')) as z:
        old = {k: z[k] for k in ('q', 'keys', 'layout', 'summary', 'tree', 'W64-path', 'W64-leaf', 'bank')}
        eq(banks, z['live'][z['bank']])
        eq(asks, z['query'])
        eq(choices['reference'], z['reference'])
        for k in ('observed', 'rank', 'score', 'accepted'):
            eq(choices['Grouped-'+k], z['Two-'+k])
    with np.load(source/(name+'-reads.npz')) as z:
        eq(reads['Grouped-full'], z['Two-forced'])
        eq(reads['suffix'], z['suffix'])
    truth = []
    for bank, query in zip(banks, asks, strict=True):
        lookup = {record: i for i, record in enumerate(bank)}
        truth.extend(lookup.get(i, -1) for i in query)
    truth = np.array(truth)
    ids = asks.ravel()
    gap = (meta[ids, 3]+rotation) % 3
    ix = np.arange(len(ids))
    yes = np.flatnonzero(truth >= 0)
    no = np.flatnonzero(truth < 0)
    eq(np.sort(ids[yes]), np.sort(ids[no]))
    valid = (gap[yes], ids[yes])
    absent = (gap[no], ids[no])
    eq(table['age'][valid], 24575-truth[yes])
    for tag in ARMS:
        dup[tag] += ranking(old, choices, tag)
        k = tag+'-'
        price = choices[k+'observed']
        best, inputs = audit386.price_inputs(price, choices['reference'])
        eq(best, choices[k+'rank'])
        near(inputs, choices[k+'features'])
        scores = audit386.apply(inputs, rule)
        near(scores, choices[k+'score'])
        use = scores > rule['threshold']
        eq(use, choices[k+'accepted'])
        rank = choices[k+'ranked'][:, :2]
        winner = rank[ix, best]
        eq(winner, choices[k+'winner'])
        offered = choices[k+'leaf'][yes] == truth[yes, None]
        located = (rank == truth[:, None]).any(1)
        hit = winner == truth
        assert not located[no].any()
        fields = dict(offered=offered.any(1), covered=located[yes], won=hit[yes],
                      right=(hit & use)[yes], wrong=(~hit & use)[yes])
        if tag in ('Dual', 'Shuffle'):
            first = offered[:, :96].any(1)
            other = offered[:, 96:].any(1)
            fields.update(first=first, second=other, uniqueSecond=other & ~first,
                          fromSecond=other & ~first & located[yes], wonSecond=other & ~first & hit[yes])
        for key, x in fields.items():
            eq(table[k+key][valid], x)
        eq(table[k+'opened'][absent], use[no])
        # Joint sequence likelihood for each prefix determines every online mixture cost.
        weight = np.where(use, .75, .0625)[:, None]
        a = np.log2(1-weight) - reads['suffix'].cumsum(1)
        b = np.log2(weight) - reads[k+'full'].cumsum(1)
        mix = -np.logaddexp2(a, b)
        near(mix, reads[k+'mix'].cumsum(1))
        benefit = reads['suffix'].mean(1) - mix[:, -1]/32
        near(table[k+'present'][valid], benefit[yes])
        near(table[k+'missing'][absent], benefit[no])


def recount(scores, table):
    assert scores['positions'] == 23040 * (2 * (95+127+159) + 63 + 95 + 191 + 127)
    for tag in ARMS:
        count = 2 if tag in ('Dual', 'Shuffle') else 1
        sizes = dict(text=3145728, keys=6291456, summary=4193792*count, layout=98304*count)
        assert scores['costs'][tag] == dict(**sizes, total=sum(sizes.values()))
        for field, data in table.items():
            if not field.startswith(tag+'-'):
                continue
            col = field.split('-')[1]
            method = np.count_nonzero if data.dtype == bool else np.mean
            near(method(data), scores['methods'][tag][col])
            for key, groups in (('gap', 'gaps'), ('delay', 'delay')):
                for value in np.unique(table[key]):
                    near(method(data[table[key] == value]), scores[groups][str(value)][tag][col])
    rng = np.random.default_rng(4162)
    draw = rng.integers(3840, size=(5000, 3840), dtype='i8')
    decisions = {}
    for title, effects in scores['effects'].items():
        a, b = title.split('-')
        for key, test in effects.items():
            x, y = table[a+'-'+key], table[b+'-'+key]
            if x.dtype == bool:
                assert int((x & ~y).sum()) == test['added']
                assert int((y & ~x).sum()) == test['lost']
            difference = (x.astype('f8') - y).mean(0)
            means = np.concatenate([difference[d].mean(1) for d in np.split(draw, 50)])
            near(np.percentile(means, [2.5, 97.5]), test['ci95'])
            near(difference.mean(), test['estimate'])
        p, m = effects['present'], effects['missing']
        ok = (p['estimate'] > 0 if title == 'Dual-Shuffle' else p['estimate'] >= .001)
        if not ok or m['estimate'] <= -.001:
            decisions[title] = 'negative'
        else:
            clear = p['ci95'][0] > 0 and m['ci95'][0] > -.001
            decisions[title] = 'success' if clear else 'inconclusive'
    order = ['negative', 'inconclusive', 'success']
    assert scores['secondary'] == decisions['Grouped-Time']
    assert scores['decision'] == min(decisions['Dual-Grouped'], decisions['Dual-Shuffle'], key=order.index)


def main(out, root):
    scores, (source, reference), rule = validate(out, root)
    table = arrays(out/'table.npz')
    meta, schedule = audit389.reconstruct(False)
    eq(table['delay'], np.tile(meta[:, 2], (3, 1)))
    eq(table['story'], np.tile(np.arange(3840), (3, 1)))
    eq(table['gap'], np.repeat([0, 32, 96], 3840).reshape(3, 3840))
    dup = dict.fromkeys(ARMS, 0)
    for r in range(3):
        for w, (banks, asks) in enumerate(schedule):
            wave(source, out, f'r{r}-w{w}', meta, r, banks, asks, rule, table, dup)
        print('Reconstructed every path and choice in rotation', r, flush=True)
    assert scores['duplicates'] == dup
    with np.load(reference/'views.npz') as z:
        saved = (z['suffix'] - z['TreeSoft']).mean(-1)
        eq(saved[:, 0], table['Grouped-present'])
        eq(saved[:, 1], table['Grouped-missing'])
    recount(scores, table)
    print('Independent CPU checks agree', scores['decision'], scores['secondary'], flush=True)


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 4
    main(*map(Path, sys.argv[1:3]))
