"""F432. Independent CPU replay of slots, choices, costs and uncertainty estimates."""
import hashlib
from pathlib import Path
import sys

import numpy as np

import audit386
import audit416
from audit257 import digest, load
from audit329 import arrays

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00420-subword-neighbor.json'
ARMS = ('Wide', 'Back', 'Adaptive', 'Broken')
N = 3840
eq = np.testing.assert_array_equal
near = audit386.near


def hashes(out, root):
    x = load(out/'verified.json')
    assert x == load(out/'scores.json') and x['setup'] == digest(out/'setup.json')
    assert x['elapsed'] == digest(out/'timings.json')
    for tag, sha in x['raw'].items():
        assert digest(out/(tag+'.npz')) == sha
    cfg = load(out/'setup.json')
    assert cfg['spec_sha256'] == digest(SPEC)
    assert load(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    for key, h in cfg['code'].items():
        assert digest(HERE/(key+'.py')) == h
    for n, name in [('376', 'width'), ('386', 'confirm')]:
        p = root/('exp_00'+n)/('001_'+name)
        assert digest(p/'verified.json') == cfg['archive']['f'+n]
        assert digest(p/'setup.json') == load(p/'verified.json')['setup']
        assert digest(p/'source.json') == load(p/'setup.json')['source']
        assert digest(p/'panel.npz') == load(p/'source.json')['panel']
    assert load(p/'setup.json')['rules']['Two'] == cfg['rule']
    assert cfg['calibration'] == digest(out/'calibration.npz')
    margin = arrays(out/'calibration.npz')['margin']
    low, high = np.sort(margin.ravel())[7679:7681]
    assert (low + high)*.5 == cfg['threshold']
    rate = (margin < cfg['threshold']).mean((1, 2))
    assert np.all((.25 <= rate) & (rate <= .75))
    sources = arrays(out/'sources.npz')
    eq(sources['active'], arrays(p/'panel.npz')['active'][256:])
    for k in ('active', 'fill'):
        assert hashlib.sha256(np.ascontiguousarray(sources[k])).hexdigest() == cfg[k]
    y, yes, no = audit386.assignment(sources)
    return x, cfg['threshold'], cfg['rule'], sources, y.reshape(2,N), np.vstack([yes, no])


def check_order(a, cut):
    keys = audit416.unit(a['anchors'])
    older = audit416.unit(a['prior'])
    index = a['layout'], audit416.nodes(keys, a['layout'])
    query = audit416.unit(a['query'])
    eq(index[1], a['summary'])
    path, ids = audit416.route(query, index, False, False)
    eq(a['leaves'], ids)
    assert path.shape == (N,1022) and ids.shape == (N,192)
    assert hashlib.sha256(np.ascontiguousarray(path)).hexdigest() == a['paths'].item()
    for start in range(0, N, 32):
        r = slice(start, start+32)
        order = ids[r]
        assert np.diff(np.sort(order), axis=-1).min() > 0
        all_values = (keys[order] * query[r, None]).sum(-1)
        direct = all_values[:, :96]
        eq(direct, a['scores'][r])
        margin = np.diff(np.sort(direct, axis=-1)[:, -2:], axis=1)[:, 0]
        eq(margin, a['margin'][r])
        for name in ARMS:
            reserve = margin < cut
            if name in ('Wide', 'Back'):
                reserve[:] = name == 'Back'
            eq(reserve, a[name+'-check'][r])
            values = all_values.copy()
            take = order[reserve, :96]
            if name == 'Broken':
                take = (take+1) % 24576
            values[reserve, 96:] = -np.inf
            values[reserve, :96] += (older[take] * query[r][reserve, None]).sum(-1)
            by_id = np.argsort(order)
            physical = np.take_along_axis(order, by_id, axis=1)
            score = np.take_along_axis(values, by_id, axis=1)
            rank = np.argsort(-score, kind='stable')[:, :2]
            eq(a[name+'-final'][r], np.take_along_axis(physical, rank, axis=1))


def replay(out, tag, threshold, rule, target):
    choice = arrays(out/(tag+'-choice.npz'))
    reads = arrays(out/(tag+'-read.npz'))
    check_order(choice, threshold)
    rows = np.arange(N)
    recent = reads['recent']
    mask = choice['Adaptive-check']
    data = dict(check=mask, recent=recent.mean(-1), located=reads['located'].mean(-1))
    for name in ARMS:
        k = name+'-'
        winner, features = audit386.price_inputs(choice[k+'observed'], choice[k+'reference'])
        eq(winner, choice[k+'rank'])
        near(features, choice[k+'features'])
        score = audit386.apply(features, rule)
        near(score, choice[k+'score'])
        take = score > rule['threshold']
        eq(take, choice[k+'accepted'])
        donor = choice[k+'final'][rows, winner]
        eq(donor, choice[k+'winner'])
        good = donor == target
        full = reads[k+'full']
        eq(full[good], reads['located'][good])
        # Cumulative predictive cost is the marginal probability of a whole
        # prefix under the two initial views. Recover all one-token costs by differencing.
        w = np.where(take, .75, .0625)[:, None]
        total = -np.logaddexp2(np.log2(w)-np.cumsum(full, axis=1),
                                np.log2(1-w)-np.cumsum(recent, axis=1))
        near(np.diff(total, prepend=0, axis=1), reads[k+'mix'])
        data[name] = (recent.sum(1)-total[:, -1])/32
        data[k+'won'] = good
        data[k+'covered'] = (choice[k+'final'] == target[:, None]).any(1)
        data[k+'accepted'] = take
    near(data['Adaptive'], np.where(mask, data['Back'], data['Wide']))
    near(data['Broken'][~mask], data['Wide'][~mask])
    data['Random'] = (data['Back']*mask.sum() + data['Wide']*(~mask).sum()) / N
    data['Ceiling'] = np.maximum(data['Back'], data['Wide'])
    print('CPU checked ranks, decisions and every token', tag, flush=True)
    return data


def measures(x, table):
    for i, side in enumerate(('present', 'missing')):
        for scope, stats in x['cells'][side].items():
            gap, choice = scope.split('-')
            show = np.ones((2, N), bool)
            if gap != 'all':
                show[1-int(gap)//32] = False
            if choice != 'all':
                show &= table['check'][:,i] == (choice == 'low')
            assert show.sum() == stats['count']
            if not show.any():
                continue
            for key in table:
                values = table[key][:,i][show]
                near(values.sum() if values.dtype == bool else values.mean(), stats[key])
            for name in (*ARMS,'Random'):
                a = table[name][:,i][show]
                b = table['Wide'][:,i][show]
                assert (a > b).sum() == stats[name+'-better']
                assert (a < b).sum() == stats[name+'-worse']
                if name in ARMS:
                    for field in ('-covered', '-won'):
                        w = table[name+field][:,i][show]
                        u = table['Wide'+field][:,i][show]
                        assert (w & ~u).sum() == stats[name+field+'-added']
                        assert (u & ~w).sum() == stats[name+field+'-lost']
    rng = np.random.default_rng(4321)
    draw = rng.integers(N, size=(5000,N), dtype='i8')
    zero = np.zeros_like(table['Wide'])
    for name, comparison in x['effects'].items():
        a,b = name.split('-')
        values = table[a]-table.get(b, zero)
        for j, key in enumerate(('present', 'missing')):
            paired = values[:,j].mean(0)
            test = np.concatenate([paired[r].mean(1) for r in np.split(draw,20)])
            near([paired.mean(), *np.percentile(test, [2.5,97.5])], comparison[key])
    for candidate, decision in [('Back','secondary'), ('Adaptive','decision')]:
        refs = ['Wide', 'Recent']
        if candidate == 'Adaptive':
            refs.extend(['Back','Broken','Random'])
        trials = [x['effects'][candidate+'-'+name] for name in refs]
        benefit = trials[0]['present'][0] >= .001 and min(v['present'][0] for v in trials) > 0
        safe = min(v['missing'][0] for v in trials[:2]) > -.001
        lower = min(v['present'][1] for v in trials)>0 and min(v['missing'][1] for v in trials[:2])>-.001
        expected = 'negative' if not (benefit and safe) else 'success' if lower else 'inconclusive'
        assert expected == x[decision]


def main(out, root):
    x, threshold, rule, src, y, paired = hashes(out, root)
    data = [replay(out, f'g{gap}-b{b}', threshold, rule, y[b]) for gap in (0,32) for b in range(2)]
    stats = arrays(out/'table.npz')
    assert set(stats) == set(data[0])
    for k in stats:
        rows = np.stack([item[k] for item in data]).reshape(2, 2*N)[:, paired]
        near(rows, stats[k])
    measures(x, stats)
    clocks = load(out/'timings.json')
    for name in ARMS:
        s = x['timing'][name]
        include = ['common', name]
        if name != 'Wide':
            include.append('extra')
        times = sum(sum(v[k].values()) for v in clocks for k in include)
        near(s['total'], times)
    print('Matched trial counts, bootstrap intervals and verdicts', x['decision'], x['secondary'], flush=True)


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 3
    main(*map(Path, sys.argv[1:]))
