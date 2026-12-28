"""F127 CPU self-review via the F125 verifier. No practice or scoring imports."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
import torch

import verify_rolling_loss as audit
from verify_rolling_loss import (END, MIX, MOST, ORDERS, SIZE, LN2, archive, digest, fingerprint,
                                 identical, load, losses, past, read, teach)

START, STOP = 4068, 12260
POINTS = (0, 4068, 4324, 6116, 12260, 16384)
CANDIDATES = ('Single', 'Permanent', 'Rolling')
F125 = '36e03e44c39f30728e70a33be7946b9be3fd114faa8042c20959e1c85029f492'
INFO = '548939f540389ec9fb44a844cfb3f6c2ad6b5bce9186f4ec8ecd71202ab576b7'
PINS = dict(Gradual='ca207c5f996add91286081b5845b9b7fee42211ea4c85e45e927b1975e151960',
            Control='f040e8f7b72e0eae3a2ed35d1a603d7f76ba08138f8d8510785730f2143691aa',
            labels='205e0e8819cf5677a11045a8ba240d1c338ff8753a0fee3da776b237ef833b3a',
            tests=past.PINS['tests'])


def expected(old):
    """Consume each source queue in original order. Keep story replacements paired."""
    fresh, stories = old['Fresh'], old['Control']
    flags = old['fresh_labels']
    assert fresh.shape == stories.shape == (END, 129) and flags.shape == (12288,)
    assert fresh.dtype == stories.dtype == np.uint8 and flags.dtype == bool
    changed = np.flatnonzero(np.any(fresh != stories, axis=1))
    np.testing.assert_array_equal(changed, START+np.flatnonzero(flags))
    queues = [iter(START+np.flatnonzero(flags[:MIX] == bit)) for bit in [False, True]]
    rng = np.random.default_rng(1272701)
    mapping, new = np.arange(END), np.zeros(12288, bool)
    for i in range(8):
        play = set(rng.permutation(np.arange(1024))[:32+64*i])
        for j in range(1024):
            index = 1024*i+j
            new[index] = j in play
            mapping[START+index] = next(queues[int(new[index])])
    assert all(next(queue, None) is None for queue in queues)
    np.testing.assert_array_equal(np.sort(mapping), np.arange(END))
    return dict(Gradual=fresh[mapping], Control=stories[mapping], tests=old['tests'], labels=new)


def inputs(prior, root):
    teach.pin(prior/'summary.json', F125)
    teach.pin(prior/'data.json', INFO)
    old = archive(prior/'data.npz')
    assert {k: digest(x) for k, x in old.items()} == read(prior/'data.json')['sha256']
    rows = expected(old)
    actual = archive(root/'data.npz')
    assert set(actual) == set(rows) == set(PINS)
    for k in rows:
        identical(actual[k], rows[k], k)
        assert digest(rows[k]) == PINS[k]
    assert read(root/'data.json') == dict(seed=1272701, sha256=PINS)
    print('Verified source order, warmup and return, all paired replacements, probe and data pins.')
    return old, rows


def manifest(folder, order, name, arm):
    meta = read(folder/'state.json')
    assert set(meta) == {'source', 'torch', 'name', 'arm', 'order', 'trigger', 'alerts',
                         'fingerprints', 'checks', 'copies'}
    assert (meta['order'], meta['name'], meta['arm']) == (order, name, arm)
    assert re.fullmatch('[0-9a-f]{40}', meta['source']) and type(meta['torch']) is str and meta['torch']
    t = meta['trigger']
    assert t is None or type(t) is int and 0 <= t <= END
    required = {f'{n:05}.pt' for n in POINTS}
    if t:
        required.update(('moving.pt', 'saved.pt'))
    assert {x.name for x in folder.glob('*.pt')} == required
    assert {x.name for x in folder.glob('*.npy')} == {f'test_{n:05}.npy' for n in POINTS}
    assert {x.name for x in folder.glob('*.npz')} == {'trace.npz'}
    assert set(meta['fingerprints']) == set(map(str, POINTS))
    stamps = {}
    for filename in sorted(required):
        saved = load(folder/filename)
        n = int(filename[:5]) if filename[0].isdigit() else None
        copies = 2 if n is not None and t is not None and n >= t else 1
        assert type(saved) is list and len(saved) == copies
        teach.separate(saved)
        assert past.natural.resident_bytes(saved) == SIZE*copies
        stamps[filename] = fingerprint(saved)
        if n is not None:
            assert stamps[filename] == meta['fingerprints'][str(n)]
    return meta, stamps


def regions(flags):
    if flags is None:
        return dict(all=np.arange(END))
    joint = np.arange(START, STOP)
    plays = joint[flags[:MIX]]
    groups = {'before': np.arange(START), 'mix': joint, 'return': np.arange(STOP, END),
              'play': plays, 'story': joint[~flags[:MIX]], 'first': plays[:256], 'last': plays[-256:],
              'all': np.arange(END)}
    for key in ('play', 'story'):
        idx = groups[key]
        for i in range(8):
            groups[key+str(i)] = idx[(idx-START)//1024 == i]
    return groups


def verify_run(folder, order, name, arm, data, flags, versions):
    raw = archive(folder/'trace.npz')
    t, alerts, checks, copies = audit.trace(arm, raw)
    meta, hashes = manifest(folder, order, name, arm)
    versions.add((meta['source'], meta['torch']))
    teach.check(meta, dict(trigger=t, checks=checks), str(folder))
    teach.progress.exact_fields(meta['alerts'], alerts, str(folder))
    online, chosen = raw['online'], raw['updates']
    targets = int(np.count_nonzero(online >= 0))
    held, probes = {}, {}
    tests = dict(story=np.arange(506), play=np.arange(506, 1012))
    for n in POINTS:
        pair = t is not None and n >= t
        held[n] = losses(np.load(folder/f'test_{n:05}.npy'), (1012, 128, 1+int(pair)))
        probes[str(n)] = past.evaluate(held[n], tests, 0 if pair else None)
    if t == 0:
        identical(held[0][:, :, 0], held[0][:, :, 1], 'initial probes')
        identical(online[0, :, 0], online[0, :, 1], 'initial forecasts')
    series = audit.clocks(MOST[order], meta, hashes, chosen, copies, held)
    audit.samples(folder, t, online, data[name], data['tests'], held)
    used = np.zeros(END, bool)
    cost = past.charge(t, used, copies, chosen, SIZE)
    cost['checks'] = checks
    assert cost['targets'] == targets and cost['first']+cost['second'] == END
    results = dict(online=past.evaluate(online, regions(flags), t, chosen), probes=probes, cost=cost,
                   trigger=t, alerts=alerts, test_targets=sum(probe.size for probe in held.values()))
    record = dict(raw=online, trigger=t, checked=used, updates=chosen, series=series, held=held)
    print(order, name, arm, 'checks', checks, 'trigger', t, 'verified writes, clocks, FP64 and costs', cost,
          flush=True)
    return results, record


def exposure(raw, t, flags):
    history = raw[:, 32:, 0].sum(axis=1, dtype=float)/(96*LN2)
    assert audit.crossings(history)['Rolling'] == t
    base = np.lib.stride_tricks.sliding_window_view(history, 256)[START-287:STOP-287]
    recent = np.lib.stride_tricks.sliding_window_view(history, 32)[START-31:STOP-31]
    avg = base.mean(axis=1)
    deviations = base-avg[:, None]
    limit = avg+15/16*np.sqrt(np.einsum('ij,ij->i', deviations, deviations)/255)
    curve = np.stack([recent.mean(axis=1), limit, avg], axis=1)
    excess = curve[:128, 0]-limit[:128]
    hits = np.flatnonzero(flags)+START+1
    before = None if t is None else audit.backup(t)
    stats = dict(first=int(hits.min()-START), early=int((hits <= START+128).sum()),
                 peak_at=int(excess.argmax()+1), peak=float(excess.max()), backup=before,
                 delay=None if t is None else t-START, seen=None if t is None else int((hits <= t).sum()),
                 saved_seen=None if t is None else int((hits <= before).sum()))
    return stats, curve


def verdict(arms, quiet, first):
    def score(name, kind, step):
        return arms[name]['probes'][str(step)][kind]['pair']

    group = arms['Rolling']
    t = group['trigger']
    s0, s1, s2 = [score('Rolling', 'play', step) for step in (START, STOP, END)]
    checks = dict(acquire=s1 <= s0-.03, retain=s2 <= s1+.03,
                  story=all(score('Rolling', 'story', k) <= score('Rolling', 'story', START)+.03
                            for k in (STOP, END)))
    for comparator in ('Single', 'Permanent'):
        comparisons = [group['online'][k]['pair'] <= arms[comparator]['online'][k]['pair']+.03
                       for k in ('story', 'mix', 'return', 'play')]
        for kind in ('play', 'story'):
            delta = -.03 if (comparator, kind) == ('Single', 'play') else .03
            comparisons.append(score('Rolling', kind, END) <= score(comparator, kind, END)+delta)
        checks[comparator.lower()] = all(comparisons)
    timely = quiet is None and t is not None and first <= t-START <= 128
    quality = all(checks.values())
    saved = group['cost']['targets'] < arms['Permanent']['cost']['targets']
    return dict(**checks, timely=timely, quality=quality, passed=quality and timely, saved=timely and quality and saved)


def verify(prior, root):
    old, rows = inputs(prior, root)
    previous = read(prior/'summary.json')
    summary = read(root/'summary.json')
    page = (root/'comparison.html').read_text()
    viewer = json.JSONDecoder().raw_decode(page.split('const src=', 1)[1])[0]
    assert viewer['results'] == summary
    versions = {'Fresh': set(), 'Gradual': set()}
    results, choices = {}, {}
    for order in ORDERS:
        records, streams = {}, {}
        for name, home, data, field in [('Fresh', prior, old, 'fresh_labels'), ('Gradual', root, rows, 'labels')]:
            k = order+'/'+name
            flags = data[field]
            assert viewer['flags'][name] == ''.join(map(str, flags[:MIX].astype(int)))
            plain = name+'Control'
            streams[plain], streams[name] = data['Control'], data[name]
            ctrl, records[plain, 'Monitor'] = verify_run(home/order/'Control'/'Monitor', order, 'Control',
                                                        'Monitor', data, None, versions[name])
            if name == 'Fresh':
                assert previous['plain'][order]['Control'] == {rule: ctrl['alerts'].get(rule) for rule in audit.ALERTS}
            arms, choices[k] = {}, {}
            for arm in CANDIDATES:
                m, h = verify_run(home/order/name/arm, order, name, arm, data, flags, versions[name])
                records[name, arm] = h
                choices[k][arm] = ''.join(map(str, h['updates']))
                arms[arm] = m
                if name == 'Fresh':
                    teach.check(m, previous['cases'][k]['arms'][arm], arm)
            info, curve = exposure(records[name, 'Single']['raw'], arms['Rolling']['trigger'], flags)
            np.testing.assert_allclose(viewer['curves'][k], curve, rtol=0, atol=5.01e-9)
            gates = verdict(arms, ctrl['alerts'].get('Rolling'), info['first'])
            results[k] = dict(arms=arms, control=ctrl, exposure=info, gates=gates)
            print(k, 'exposure', info, 'gates', gates, flush=True)
        past.common_history(records, streams)
        del records
    assert all(len(x) == 1 for x in versions.values())
    assert viewer['choices'] == choices
    teach.progress.exact_fields(summary, results, 'F127')
    print('Verified all F125 references, probes, histories, deadlines, trigger and role diagnostics.')


def compare(left, right):
    assert left.resolve() != right.resolve()
    past.same_archive(left/'data.npz', right/'data.npz', PINS)
    revisions = [set(), set()]
    for order in ORDERS:
        for name, methods in [('Gradual', CANDIDATES), ('Control', ('Monitor',))]:
            for arm in methods:
                a, b = (p/order/name/arm for p in (left, right))
                logical = []
                for j, folder in enumerate((a, b)):
                    meta, stamps = manifest(folder, order, name, arm)
                    revisions[j].add((meta.pop('source'), meta['torch']))
                    logical.append(json.dumps([meta, stamps], sort_keys=True, allow_nan=False))
                assert logical[0] == logical[1]
                past.same_archive(a/'trace.npz', b/'trace.npz', ('online', 'updates'))
                for p in a.glob('*.npy'):
                    identical(np.load(p), np.load(b/p.name), p.name)
                print(order, name, arm, 'all arrays, decisions, model and optimizer states match')
    assert all(len(x) == 1 for x in revisions)
    for filename in ('data.json', 'summary.json', 'comparison.html'):
        assert (left/filename).read_bytes() == (right/filename).read_bytes(), filename
    print('Exact logical repeat, allowing code revision and serialization metadata differences.')


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare', action='store_true')
    parser.add_argument('left', type=Path)
    parser.add_argument('right', type=Path)
    args = parser.parse_args()
    (compare if args.compare else verify)(args.left, args.right)


if __name__ == '__main__':
    main()
