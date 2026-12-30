"""F352. Search paired banks, price four finalists and open or fall back to the suffix."""
from pathlib import Path
import sys

import numpy as np
import torch

import audit352
import storybank_index as index
import storybank_probe as probe
import subword_gap as gap
import subword_suffix as old
from subword_common import bind, digest, load, observations, write

SPEC = audit352.SPEC
MODULES = sorted(set(gap.MODULES) | {'scale_index', 'beam_index', 'storybank_index',
                 'storybank_probe', 'subword_storybank', 'audit352', 'test_subword_storybank'})
eq = np.testing.assert_array_equal
unpack = gap.prior.core.unpack


def inputs(data, cache):
    gap.panel.inputs(data, cache)
    packet, summary = audit352.sources(data)
    paths = gap.panel.recent.paths(data)
    cfg = bind(paths[257], SPEC, MODULES)
    assert '4090' in cfg['device'] and torch.get_float32_matmul_precision() == 'highest'
    prior, _, _, _, lm, models, pieces = old.inputs(paths[325], data, cache)
    cfg.update(f348=audit352.F348, frozen=prior['frozen'], parameters=prior['parameters'])
    assert summary['frozen'] == cfg['frozen']
    return cfg, packet, lm, models, pieces, old.centers(paths)


def texts(packet, pilot):
    x = packet['windows'][packet['arrival'].ravel()]
    x = x[:512] if pilot else x[512:]
    return x[:, :64].copy(), x[:len(x)//2, 64:160].copy(), x[:len(x)//2, 160:].copy()


def features(models, records, query, centers, timing):
    p0, p, ps = old.clock('key-record', timing, old.index, models, records, centers[0], 1)
    q0, q, qs = old.clock('key-query', timing, old.index, models,
                          query.reshape(-1, 16), centers[1], 6)
    return dict(p0=p0, q0=q0, ps=ps, qs=qs), p, q


def reference_cost(lm, query):
    return np.column_stack([old.story(lm, query[:, :j], query[:, j:j+32])['cost']
                            for j in (32, 64)])


def report_match(data, packet, wire, refs):
    directory = data/'exp_00348/001_gap/Gap32'
    count = len(wire['ps'])
    orig = np.argsort(packet['trials'][512:])[:count]
    with np.load(directory/'features.npz') as f:
        eq(wire['p0'], f['record'][:count])
        eq(wire['q0'].reshape(-1, 6, 1024), f['query'].reshape(-1, 6, 1024)[orig[:len(wire['qs'])]])
    n = len(refs['suffix'])
    eq(refs['suffix'], unpack(directory/'results-Suffix.npz')['cost'][orig[:n]])
    for address, name in enumerate(gap.base.FIXED):
        eq(refs['located'][address::4],
           unpack(directory/('results-'+name+'.npz'))['cost'][orig[address:n:4]])
    return n


def references(lm, records, query, target, timing):
    suffix = old.clock('read-suffix', timing, old.story, lm, query, target)['cost']
    located = old.clock('read-located', timing, old.story, lm,
                        np.column_stack((records[:len(query)], query)), target)['cost']
    return dict(suffix=suffix, located=located)


def prepare(lm, models, pieces, records, query, wire, p, q, plan, ref, timing, check):
    """Score each anonymous bank separately. No label or unseen targets enter search."""
    ranks = []
    trees = []
    for bank, idx in zip(plan['bank'], plan['query'], strict=True):
        args = (records[bank], query[idx], p[bank], q[idx], wire['ps'][bank], wire['qs'][idx], pieces)
        winners, trace = index.finalists(*args, timing)
        if check:
            # Keep records, randomly reorder complete queries and replace half the others.
            perm = np.random.default_rng(3524).permutation(len(idx))
            perm[len(idx)//2:] = perm[-1]
            moved = [x[perm] if i in (1,3,5) else x for i,x in enumerate(args)]
            other, _ = index.finalists(*moved, {})
            for k in index.METHODS:
                eq(other[k], winners[k][perm])
        ranks.append(winners)
        trees.append(trace)
    saved = {k:np.stack([row[k] for row in ranks]) for k in index.METHODS}
    paths = {k:np.stack([row[k] for row in trees]) for k in trees[0]}
    n = plan['bank'].shape[1]
    trial = plan['query'].ravel()
    choices = {}
    for k in index.METHODS:
        row = probe.gather(plan, saved[k])
        suffix = query[trial]
        past = records[row.ravel()]
        observed = old.clock(k+'-price', timing, old.price, lm, past, np.repeat(suffix, 4, axis=0))
        observed = observed.reshape(len(row), 4, 96)
        with index.charge(timing, k+'-guard'):
            decision = index.price(observed, ref[trial], n)
        if check:
            # Independent column-by-column construction verifies every pair in the first 32.
            for j in range(4):
                eq(old.price(lm, records[row[:32, j]], suffix[:32]), observed[:32, j])
            audit352.refusal(observed, ref[trial], n, decision)
        choices[k] = dict(observed=observed, **decision)
    return saved, paths, choices


def score(lm, query, target, records, plan, ranking, choices, suffix, timing, check):
    """Only now access the answers to measure deployed cost under fixed decisions."""
    trial = plan['query'].ravel()
    costs = {}
    for k in index.METHODS:
        row = probe.gather(plan, ranking[k])
        rank = choices[k]['rank']
        chosen = row[np.arange(len(row)), rank]
        first = np.column_stack((records[row[:, 0]], query[trial]))
        priced = np.column_stack((records[chosen], query[trial]))
        a = old.clock(k+'-read-first', timing, old.story, lm, first, target[trial])['cost']
        b = old.clock(k+'-read-price', timing, old.story, lm, priced, target[trial])['cost']
        if check:
            base = old.story(lm, query[trial[:32]], target[trial[:32]])['cost']
            direct = old.story(lm, priced[:32], target[trial[:32]])['cost']
            mask = choices[k]['accepted'][:32, None]
            eq(np.where(mask, direct, base), np.where(mask, b[:32], suffix[trial[:32]]))
        costs[k] = dict(first=a, priced=b)
    return costs


def evidence(cfg, out, data, packet, lm, models, pieces, centers):
    # Reproduce the previously published F348 features and readouts before the new pilot.
    records, queries, targets = texts(packet, False)
    wire, _, _ = features(models, records[:256], queries[:256], centers, {})
    refs = references(lm, records[:256], queries[:256], targets[:256], {})
    matched = report_match(data, packet, wire, refs)
    for plan in probe.assignments(False).values():
        probe.visibility(plan)
    plan = probe.assignments(True)[384]
    probe.visibility(plan)
    records, queries, targets = texts(packet, True)
    wire, p, q = features(models, records, queries, centers, {})
    bank = plan['bank'][0]
    keys = wire['ps'][bank]
    full = index.build(keys, 'Grouped')
    subset = keys[:16]
    exact = index.search(full, keys, subset, 128)[2]
    truth = np.arange(16)
    eq(exact[:, 0], truth)
    eq(exact, index.exact(index.directions(keys), index.directions(subset)))
    damaged = index.search(full, keys, np.roll(subset, 1, axis=0), 128)[2]
    eq(damaged[:, 0], np.roll(truth, 1))
    assert not (damaged[:, 0] == truth).any()
    ref = reference_cost(lm, queries)
    saved, paths, choices = prepare(lm, models, pieces, records, queries, wire, p, q,
                                    plan, ref, {}, True)
    for k in index.TREES:
        width = tuple(paths[k+'-'+field].shape[2] for field in ('path', 'leaf'))
        assert width == index.tree.cost(384, 16)
    refs = references(lm, records, queries, targets, {})
    costs = score(lm, queries, targets, records, plan, saved, choices, refs['suffix'], {}, True)
    gain = float((refs['suffix']-refs['located']).mean())
    pilot = dict(suffix=float(refs['suffix'].mean()), located=float(refs['located'].mean()),
                 gain=gain, opens=int(choices['Grouped']['accepted'].sum()))
    assert np.isfinite(gain) and len(costs) == 5
    print('Pilot', pilot, flush=True)
    counts = dict(archives=(0, 4), pilots=(0, 512), report=(0, 8192), paired=(0, 4096),
                  opportunity=(int(gain < .02), 256), prior=(0, matched), exact=(0, 16),
                  damage=(0, 16), order=(0, 256), paths=(0, 512), refusal=(0, 32),
                  thresholds=(0, probe.checks()))
    cfg.update(pilot=pilot, observations=observations(SPEC, counts))
    assert cfg['frozen'] == old.old.frozen((lm, *models))
    write(out/'setup.json', cfg)


@torch.no_grad()
def main(mode, out, data, cache):
    assert mode in ('preflight', 'run', 'verify')
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.30)
    out.mkdir(exist_ok=True, parents=True)
    cfg, packet, lm, models, pieces, centers = inputs(data, cache)
    if mode == 'preflight':
        return evidence(cfg, out, data, packet, lm, models, pieces, centers)
    setup = load(out/'setup.json')
    assert all(row['value'] == 0 for row in setup.pop('observations'))
    assert setup.pop('pilot')['gain'] >= .02 and setup == cfg
    verify = mode == 'verify'
    raw, times, tables = {}, {'shared':{}}, {}

    def save(tag, fields):
        raw[tag] = old.reader.store(out, tag, fields, verify)
    records, queries, targets = texts(packet, False)
    wire, p, q = features(models, records, queries, centers, times['shared'])
    save('keys', wire)
    ref = old.clock('cost-reference', times['shared'], reference_cost, lm, queries)
    save('reference', dict(prior=ref))
    fixed = {}
    for n, plan in probe.assignments(False).items():
        size = str(n)
        print('Selecting', n, flush=True)
        times[size] = {}
        saved, paths, choices = prepare(lm, models, pieces, records, queries, wire, p, q,
                                        plan, ref, times[size], False)
        save(size+'-ranking', dict(**plan, **saved))
        save(size+'-trees', paths)
        for k, x in choices.items():
            save(size+'-'+k+'-choice', x)
        fixed[n] = plan, saved, choices
        print('Decisions fixed', n, times[size], flush=True)
    refs = references(lm, records, queries, targets, times['shared'])
    assert report_match(data, packet, wire, refs) == 4096
    save('read-reference', refs)
    for n, (plan, saved, choices) in fixed.items():
        size = str(n)
        costs = score(lm, queries, targets, records, plan, saved, choices,
                      refs['suffix'], times[size], False)
        labels = probe.visibility(plan)[0]
        results = {}
        for k in index.METHODS:
            save(size+'-'+k+'-read', costs[k])
            results[k] = probe.outcomes(labels, saved[k].reshape(-1, 4), choices[k],
                                         costs[k]['first'], costs[k]['priced'],
                                         refs['suffix'][plan['query'].ravel()])
        tables[size] = probe.evaluate(n, plan, results, refs)
        print(size, tables[size]['decision'], tables[size]['effects'], flush=True)
    assert cfg['frozen'] == old.old.frozen((lm, *models))
    result = dict(setup=digest(out/'setup.json'), raw=raw, banks=tables,
                  decision=tables['6144']['decision'])
    if verify:
        assert result == load(out/'scores.json')
        write(out/'verified.json', result)
    else:
        assert all(np.isfinite(t) and t > 0 for m in times.values() for t in m.values())
        write(out/'timings.json', times)
        write(out/'scores.json', result)


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 5
    main(sys.argv[1], *map(Path, sys.argv[2:]))
