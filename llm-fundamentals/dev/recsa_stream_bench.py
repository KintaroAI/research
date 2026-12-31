"""F531. Replay a bounded incremental index with frozen scorers and time the reader."""
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

import pageclose_index as tree
import pageclose_panel as panel
import recsa_stream_io as io
import recsa_stream_read as reader
import recsa_stream_stats as stats
import recsa_utility_model as utility
from recsa_utility import save
from subword_common import digest, fingerprint, load, observations, write

eq = np.testing.assert_array_equal


def close(x, y):
    np.testing.assert_allclose(x, y, atol=2.e-11, rtol=0)


def compare(last, ix, ids, obs, ref, w):
    eq(ids, last['final'][ix])
    eq(obs, last['observed'][ix])
    eq(ref, last['reference'][ix])
    eq(w[:, 1:].argmax(1), last['rank'][ix])
    eq(w[:, 0] == .25, last['accepted'][ix])


def single(lm, text, q, obs, ref, fitted, keys, v):
    other, suffix = reader.visible(lm, text, q, 'Single')
    eq(other[:, :, :32], obs[:, :, :32])
    eq(other[:, :, -32:], obs[:, :, -32:])
    eq(suffix[:, 32:], ref[:, 32:])
    w = reader.priors(fitted, other, suffix, keys, v, ['Single'])
    return dict(single_observed=other, single_reference=suffix, **w)


def qualify(cfg, src, data, address, wave, models):
    from test_recsa_stream import checks
    checks()
    lm, writer, fitted = models
    records, q, ask = panel.frame(data, 0)
    keys = io.arrays(src/'b0-keys.npz')
    old = io.arrays(src/'b0-52-Cap.npz')
    n = 52*panel.BLOCK
    index = tree.make('Cap')
    reader.store(index, writer, records[:n])
    eq(index.key[:n], keys['key'][:n])
    ix = np.flatnonzero(wave[ask] == 52)[:512]
    assert len(ix) == 512
    v, ids = reader.search(index, writer, q[ix])
    eq(v, keys['v'][ix])
    eq(ids, old['final'][ix])
    assert ids.max() < n
    ix, ids = ix[:32], ids[:32]
    text = records[ids]
    legacy = reader.visible(lm, text, q[ix], 'Legacy')
    obs, ref = reader.visible(lm, text, q[ix])
    eq(obs, legacy[0])
    eq(ref, legacy[1])
    soft = reader.priors(fitted, obs, ref, index.key[ids], v[:32], ['Soft'])['Soft']
    compare(old, ix, ids, obs, ref, soft)
    direct = single(lm, text, q[ix], obs, ref, fitted, index.key[ids], v[:32])
    cfg['drift'] = stats.drift(dict(observed=obs, reference=ref, Soft=soft, **direct))
    damage = q[ix].copy()
    damage[:, -16:] = (damage[:, -16:]+1)%10000
    alt, alt_ref = reader.visible(lm, text, damage)
    eq(obs[:, :, :-16], alt[:, :, :-16])
    eq(ref[:, :-16], alt_ref[:, :-16])
    assert (alt != obs).any() and (alt_ref != ref).any()
    changed_obs, changed_ref = reader.visible(lm, text, damage, 'Single')
    eq(direct['single_observed'][:, :, :-16], changed_obs[:, :, :-16])
    eq(direct['single_reference'][:, :-16], changed_ref[:, :-16])
    y = data['obs'][ask[ix], 320:]
    costs = reader.read(lm, q[ix], y, text, 'Soft', soft)
    eq(costs[:, 0], io.arrays(src/'b0-references.npz')['recent'][ix])
    previous = io.arrays(src/'b0-52-read.npz')
    eq(costs[:, 1], previous['Cap-full'][ix])
    close(utility.issued(soft, costs), previous['Cap-mix'][ix])
    y2 = y.copy()
    y2[:, 8:] = (y2[:, 8:]+1)%10000
    again = reader.read(lm, q[ix], y2, text, 'Soft', soft)
    eq(again[:, :, :8], costs[:, :, :8])
    assert not np.array_equal(again[:, :, 8:], costs[:, :, 8:])
    cfg['pilot'] = dict(first=fingerprint(wave), address=fingerprint(address), price=fingerprint(obs),
                        forecast=fingerprint(costs), accepted=int((soft[:, 0] == .25).sum()))
    cfg['observations'] = observations(io.SPEC, dict(archives=(0, 8), stories=(0, 1920),
        protected=(0, 1920), search=(0, 512), pricing=(0, 32), forecast=(0, 32),
        causal=(0, 32), arithmetic=(0, 5), thresholds=(0, 5)))
    print('Matched 512 query keys and searches, all pilot prices, choices and predictions.')


def select(src, data, models, wave, bank):
    lm, writer, fitted = models
    records, q, ask = panel.frame(data, bank)
    prefix = f'b{bank}-'
    keys = io.arrays(src/(prefix+'keys.npz'))
    start = perf_counter()
    index = tree.make('Cap')
    elapsed = perf_counter()-start
    packets = {}
    for k in panel.STOPS:
        stop = k*panel.BLOCK
        torch.cuda.synchronize()
        start = perf_counter()
        reader.store(index, writer, records[index.n:stop])
        torch.cuda.synchronize()
        elapsed += perf_counter()-start
        eq(index.key[:stop], keys['key'][:stop])
        eq(index.text[:stop], records[:stop])
        ix = np.arange(len(ask)) if k == 64 else np.flatnonzero(wave[ask] == k)
        v, ids = reader.search(index, writer, q[ix])
        assert ids.min() >= 0 and ids.max() < stop and (ids[:,0] != ids[:,1]).all()
        eq(v, keys['v'][ix])
        obs, ref = reader.visible(lm, records[ids], q[ix])
        w = reader.priors(fitted, obs, ref, index.key[ids], v)
        w.update(single(lm, records[ids], q[ix], obs, ref, fitted, index.key[ids], v))
        old = io.arrays(src/(prefix+str(k)+'-Cap.npz'))
        compare(old, ix, ids, obs, ref, w['Soft'])
        packets[k] = dict(ix=ix, ask=ask[ix], ids=ids, observed=obs, reference=ref, **w)
        print(bank, k, 'saved choices', len(ix), flush=True)
    return index, packets, elapsed


def forecasts(src, data, lm, packets, bank):
    records, q, ask = panel.frame(data, bank)
    prefix = f'b{bank}-'
    reference = io.arrays(src/(prefix+'references.npz'))
    for k, p in packets.items():
        ix = p['ix']
        y = data['obs'][ask[ix], 320:]
        costs = reader.read(lm, q[ix], y, records[p['ids']])
        eq(costs[:, 0], reference['recent'][ix])
        chosen = p['Soft'][:, 1:].argmax(1)
        previous = io.arrays(src/(prefix+str(k)+'-read.npz'))
        eq(costs[np.arange(len(ix)), chosen+1], previous['Cap-full'][ix])
        eq(p['Soft'], p['Legacy'])
        for name in reader.NAMES[2:]:
            p[name+'-out'] = utility.issued(p[name], costs)
        close(p['Soft-out'], previous['Cap-mix'][ix])
        p['Recent-out'], p['First-out'] = costs[:, 0], costs[:, 1]
        p['read'] = costs


def gpu():
    """Fail the benchmark if another process has a compute context on this device."""
    rows = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid',
                                    '--format=csv,noheader,nounits'], text=True)
    apps = [(int(x), y.strip()) for x,y in (r.split(',') for r in rows.splitlines())]
    uuid, = [y for x,y in apps if x == os.getpid()]
    assert [x for x,y in apps if y == uuid] == [os.getpid()], apps
    return uuid


def bench(data, models, indices, results, builds):
    rng = np.random.default_rng(5311)
    samples = np.stack([rng.choice(1920, 512, replace=False) for _ in (0,1)])
    inputs = []
    for b, rows in enumerate(samples):
        _, q, ask = panel.frame(data, b)
        inputs.append((q[rows], data['obs'][ask[rows], 320:]))
    log = dict(build=builds, sample=samples.tolist(), rounds=[], uuid=gpu(),
               bytes=[obj.space() for obj in indices])
    names = reader.NAMES
    for r in range(-1, len(names)):
        order = names if r < 0 else names[r:]+names[:r]
        times = {}
        assert gpu() == log['uuid']
        for name in order:
            pair = times[name] = []
            for b in (0, 1):
                torch.cuda.synchronize()
                begin = perf_counter()
                scores, sections = reader.pipeline(models, indices[b], name, *inputs[b])
                torch.cuda.synchronize()
                duration = perf_counter()-begin
                expected = results[b][64][name+'-out'][samples[b]]
                close(scores, expected)
                pair.append(dict(seconds=duration, stages=sections, forecast=fingerprint(expected)))
        assert gpu() == log['uuid']
        if r >= 0:
            log['rounds'].append(dict(order=list(order), rows=times))
        print('timing', r, {k:round(sum(v['seconds'] for v in row), 4)
                            for k,row in times.items()}, flush=True)
    return log


def metrics(results, address, wave, new, final):
    def gather(b, name):
        x = results[b]
        z = np.empty_like(x[64][name])
        count = np.zeros(len(wave), 'i4')
        for k, p in x.items():
            if final and k != 64:
                continue
            ix = p['ask']
            take = np.ones(len(ix), bool) if final else wave[ix] == k
            z[ix[take]] = p[name][take]
            count[ix[take]] += 1
        eq(count, np.ones(len(wave), 'i4'))
        return z

    def both(name):
        return np.stack([gather(i, name) for i in (0, 1)])

    report = stats.evaluate({k:both(k+'-out') for k in reader.NAMES},
                            {k:both(k) for k in reader.NAMES[2:]}, both('ids'), address, wave, new)
    fields = ('observed', 'reference', 'single_observed', 'single_reference', 'Soft', 'Single')
    report['drift'] = stats.drift({k:both(k) for k in fields})
    return report


def study(out, src, data, address, wave, models, verify):
    raw, results, indices, builds = {}, [], [], []
    for b in (0,1):
        index, packets, elapsed = select(src, data, models, wave, b)
        for k, p in packets.items():
            tag = f'b{b}-{k}-prior'
            raw[tag] = save(out/(tag+'.npz'), p, verify)
        results.append(packets)
        indices.append(index)
        builds.append(elapsed)
    # All choices for both banks were fixed before observing test outcomes.
    for b in (0,1):
        forecasts(src, data, models[0], results[b], b)
        for k, p in results[b].items():
            tag = f'b{b}-{k}-read'
            values = {key:v for key,v in p.items() if key.endswith('-out') or key == 'read'}
            raw[tag] = save(out/(tag+'.npz'), values, verify)
    path = out/'timings.json'
    if not verify:
        write(path, bench(data, models, indices, results, builds))
    timing = stats.times([v['rows'] for v in load(path)['rounds']])
    early = metrics(results, address, wave, data['new'], False)
    rest = metrics(results, address, wave, data['new'], True)
    verdict = stats.decision(early['effects']['Two'], early['effects']['extra'],
                             timing['ratios']['Two'], timing['ratios']['Soft'])
    return dict(raw=raw, time_sha=digest(path), timing=timing, first=early, full=rest, **verdict)


@torch.no_grad()
def main(mode, out, root):
    cfg, *args = io.setup(root)
    path = out/'setup.json'
    out.mkdir(exist_ok=True, parents=True)
    if mode == 'preflight':
        qualify(cfg, *args)
        write(path, cfg)
        return
    before = load(path)
    assert all(before[k] == v for k,v in cfg.items())
    assert all(o['value'] == 0 for o in before['observations'])
    result = study(out, *args, mode == 'verify')
    assert cfg['frozen'] == io.frozen(args[-1])
    result['setup'] = digest(path)
    if mode == 'verify':
        assert result == load(out/'scores.json')
    write(out/('verified.json' if mode == 'verify' else 'scores.json'), result)
    print('Quality, practical transfer, pricing', result['forecast'], result['practical'], result['pricing'])


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('preflight', 'run', 'verify')
    main(sys.argv[1], *map(Path, sys.argv[2:]))
