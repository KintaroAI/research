"""F432. Which 96 additional key scores should an ordinary-text forecast buy?"""
from pathlib import Path
import sys

import numpy as np
import torch

import hedge_probe
import indexbatch_tree
import subword_timeread as read
import subword_twotrees as fixed
import timecheck_index as search
import timecheck_panel as panel
import timecheck_probe as report
from subword_common import bind, digest, fingerprint, load, observations, write
from subword_countwords import store

CODE = sorted(set(fixed.CODE) | set(read.CODE) |
              {'indexbatch_tree', 'timecheck_probe', 'timecheck_panel', 'timecheck_index',
               'subword_neighbor', 'test_subword_neighbor', 'audit432'})
eq = np.testing.assert_array_equal
clock = fixed.clock
story = fixed.language.story
encode = fixed.prior.width.encode
ARMS = search.ARMS


def inputs(root):
    p, base, lm, model = fixed.inputs(root)
    p[257] = root/"exp_00257/001_corpus"
    cfg = bind(p[257], panel.SPEC, CODE)
    cfg.update(frozen=base['frozen'], rule=base['rules']['Two'], archive=base,
               shards={str(k): list(v) for k,v in panel.SHARDS.items()})
    return p, cfg, (lm, model)


def calibration(data, model):
    active, fill, plan = data
    margins = []
    for gap in panel.GAPS:
        all_text = panel.material(active, fill, gap)
        for b in range(2):
            x = all_text[plan['bank'][b]]
            q = active[plan['query'][b], 160:256]
            a = encode(model, x[:, 64:])
            v = encode(model, q)
            index = indexbatch_tree.build(a, 'cuda', 5)
            first = search.first(a, index, v)
            margins.append(first['margin'])
            if not b:
                fixed.exhaustive(a, {'Grouped': index})
                sampled = {k: val[:32] for k,val in first.items()}
                paths, visits, ranked = fixed.tree.search(a, {'Grouped': index}, v[:32], 'Grouped')
                eq(paths, sampled['path'])
                eq(visits, sampled['leaves'])
                rows = fixed.tree.prekey_index.unit(a[visits[:, :96]])
                ref = np.einsum('id,ijd->ij', sampled['q'], rows)
                np.testing.assert_allclose(ref, sampled['scores'], rtol=0, atol=1.e-12)
                new, _ = search.finalists(a, None, sampled, 'Wide', .0)
                eq(ranked[:, :2], new)
    margin = np.vstack(margins).reshape(2, 2, panel.N)
    threshold = float(np.median(margin))
    assert np.isfinite(margin).all() and margin.min() >= 0
    assert ((margin < threshold).mean((1, 2)) >= .25).all()
    assert ((margin >= threshold).mean((1, 2)) >= .25).all()
    return margin, threshold


def pilot(lm, paths):
    active = panel.arrays(paths[386]/'panel.npz')['active'][:256]
    q, target = active[:, 160:256], active[:, 256:]
    recent = story(lm, q, target)['cost']
    saved = load(paths[389]/'setup.json')['pilot']
    np.testing.assert_allclose(recent.mean(), saved['suffix'], rtol=0, atol=1.e-12)
    pilot = dict(recent=float(recent.mean()))
    for gap in panel.GAPS:
        earlier = active[:, 32-gap:160-gap]
        context = panel.known_context(active, gap)
        eq(context, np.column_stack((earlier, q)))
        true = story(lm, context, target)['cost']
        wrong = story(lm, np.column_stack((np.roll(earlier, 1, axis=0), q)), target)['cost']
        assert min(wrong.mean(), recent.mean()) - true.mean() >= .02
        pilot[str(gap)] = dict(true=float(true.mean()), wrong=float(wrong.mean()))
        fixed.future_check(lm, context, target, true)
        used = np.arange(len(q)) % 2 == 1
        cost, weight = hedge_probe.mix(recent, true, used, 'Soft')
        modified = true.copy()
        modified[:, 1:] += 1.
        test, w = hedge_probe.mix(recent, modified, used, 'Soft')
        eq(weight[:, 0], w[:, 0])
        eq(w[:, 0], np.where(used, .75, .0625))
        eq(cost[:, 0], test[:, 0])
    return pilot


def qualify(paths, cfg, models, data):
    from test_subword_neighbor import TestCase
    lm, model = models
    tests = TestCase()
    tests.test_hidden_gap()
    tests.test_conflicts()
    tests.test_gates()
    tests.test_rates()
    cal, docs = panel.restore(paths, 376)
    assert docs.isdisjoint(data[1])
    cfg['pilot'] = pilot(lm, paths)
    margin, threshold = calibration(cal, model)
    cfg['threshold'] = threshold
    print('Pilot costs', cfg['pilot'], 'threshold', cfg['threshold'], flush=True)
    gates = dict(sources=2, queries=15360, fill=45312, supplied=512, candidates=32,
                 damaged=4, median=margin.size, budget=64, causal=32, outcomes=5)
    cfg['observations'] = observations(panel.SPEC, {k:(0, n) for k,n in gates.items()})
    return margin


def material(x, q, winner):
    return np.column_stack((x[winner], q))


def forecast(models, plan, active, fill, gap, b, threshold, rule, save, t):
    lm, model = models
    name = f'g{gap}-b{b}'
    common = t['common'] = {}
    extra = t['extra'] = {}
    def sources():
        x = panel.material(active, fill, gap)[plan['bank'][b]]
        return x, active[plan['query'][b], 160:256].copy()
    x, q = clock('material', common, sources)
    anchors = clock('anchor', common, encode, model, x[:, 64:])
    previous = clock('previous', extra, encode, model, x[:, :64])
    index = clock('build', common, indexbatch_tree.build, anchors, 'cuda', 5)
    vectors = clock('query', common, encode, model, q)
    start = clock('first', common, search.first, anchors, index, vectors)
    choices = {}
    for arm in ARMS:
        timers = t[arm] = {}
        final, check = clock('last', timers, search.finalists, anchors,
                             None if arm == 'Wide' else previous, start, arm, threshold)
        price = clock('price', timers, read.price, lm, x[:, 64:], q, final, rule)
        winner = final[np.arange(len(q)), price['rank']]
        choices[arm] = dict(final=final, check=check, winner=winner, **price)
    flag = choices['Adaptive']['check']
    eq(flag, choices['Broken']['check'])
    for arm in ('Wide', 'Back'):
        take = flag if arm == 'Back' else ~flag
        for k,v in choices[arm].items():
            eq(v[take], choices['Adaptive'][k][take])
    packet = dict(anchors=anchors, prior=previous, query=vectors, layout=index[0], summary=index[1],
                  scores=start['scores'], leaves=start['leaves'], margin=start['margin'],
                  paths=np.array(fingerprint(start['path'])))
    for arm, item in choices.items():
        packet.update({arm+'-'+k: v for k,v in item.items()})
    save(name+'-choice', packet)

    # Only after committing all routes may we reveal labels and continuation.
    y = panel.visibility(plan)[0].reshape(2, panel.N)[b]
    target = active[plan['query'][b], 256:]
    supplied = panel.known_context(active[plan['query'][b]], gap)
    kept = y >= 0
    eq(supplied[kept], material(x, q[kept], y[kept]))
    located = clock('located', t, story, lm, supplied, target)['cost']
    recent = clock('recent', common, story, lm, q, target)['cost']
    reads = dict(located=located, recent=recent)
    stats = dict(check=flag, recent=recent.mean(1), located=located.mean(1))
    for arm in ARMS:
        choice = choices[arm]
        winner = choice['winner']
        context = clock('pack', t[arm], material, x, q, winner)
        full = clock('text', t[arm], story, lm, context, target)['cost']
        score, _ = clock('mix', t[arm], hedge_probe.mix, recent, full, choice['accepted'], 'Soft')
        reads[arm+'-full'] = full
        reads[arm+'-mix'] = score
        stats[arm+'-cost'] = score.mean(1)
        stats[arm+'-winner'] = winner
        stats[arm+'-accepted'] = choice['accepted']
        stats[arm+'-covered'] = (choice['final'] == y[:,None]).any(1)
        eq(full[y == winner], located[y == winner])
    save(name+'-read', reads)
    print('Completed', name, flush=True)
    return stats


def timing(t):
    result = {}
    assert len(t) == 4
    for arm in ARMS:
        rows = [{**v['common'], **(v['extra'] if arm != 'Wide' else {}), **v[arm]} for v in t]
        assert all(min(k.values()) > 0 for k in rows)
        elapsed = {k: sum(v[k] for v in rows) for k in rows[0]}
        elapsed['total'] = sum(elapsed.values())
        result[arm] = elapsed
    return result


@torch.no_grad()
def main(mode, out, root):
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.15)
    paths, cfg, models = inputs(root)
    data = panel.restore(paths, 386)
    active, fill, plan = data[0]
    cfg.update(fill=fingerprint(fill), active=fingerprint(active))
    out.mkdir(parents=True, exist_ok=True)
    setup = out/'setup.json'
    if mode == 'preflight':
        margins = qualify(paths, cfg, models, data)
        cfg['calibration'] = store(out, 'calibration', dict(margin=margins), False)[0]
        assert fixed.language.old.frozen(models) == cfg['frozen']
        return write(setup, cfg)
    saved = load(setup)
    threshold = saved.pop('threshold')
    calibration_hash = saved.pop('calibration')
    assert digest(out/'calibration.npz') == calibration_hash
    assert saved.pop('pilot') and all(r['value'] == 0 for r in saved.pop('observations')) and saved == cfg
    verify = mode == 'verify'
    if verify:
        cal, docs = panel.restore(paths, 376)
        assert docs.isdisjoint(data[1])
        margins, second = calibration(cal, models[1])
        assert threshold == second
        assert store(out, 'calibration', dict(margin=margins), True)[0] == calibration_hash
    raw, trials, clocks = {}, [], []
    def save(tag, fields):
        raw[tag] = store(out, tag, fields, verify)[0]
    save('sources', dict(active=active, fill=fill, **plan))
    for gap in panel.GAPS:
        for b in range(2):
            t = {}
            trials.append(forecast(models, plan, active, fill, gap, b, threshold, cfg['rule'], save, t))
            clocks.append(t)
        assert fixed.language.old.frozen(models) == cfg['frozen']
    stats = report.table(plan, trials)
    save('table', stats)
    result = report.summarize(stats)
    if not verify:
        write(out/'timings.json', clocks)
    result.update(raw=raw, setup=digest(setup), timing=timing(load(out/'timings.json')),
                  elapsed=digest(out/'timings.json'))
    if verify:
        assert result == load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'), result)
    print('Adaptive and Back', result['decision'], result['secondary'], flush=True)


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 4 and sys.argv[1] in ('preflight', 'run', 'verify')
    main(sys.argv[1], *map(Path, sys.argv[2:]))
