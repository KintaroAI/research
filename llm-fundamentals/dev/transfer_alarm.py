"""F00075. Test F00071's All alarm on related and respelled TinyStories."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

import persistent_change as pc
from persistent_change import text

N = 6144
LATE = dict(G=8192, H=6272)   # complete excerpts omitted before the later material
ARMS = ('GH','GX','HG','GG','HH','HX','GG-drift','HH-drift')
ORDERS = dict(ordered=None, original=2702, fresh=3002)
SWAP = bytes.maketrans(b'ae', b'ea')
HASHES = {'base': '0687e4b7dd7886ce24311bd969bf3ae43db4d564aff9d5a0679fd8d0d1155880',
          'archive': 'f1b89b6d395bb3ad2e53de087f36930af14b67407a93e92c505fd2e59af9c54b',
          'stories': '74cc63e3578340435d08cd90b56122d0475ea7bf7b1ec53e9ffcb37d9000bd67'}
assert N == pc.bc.N and text.TRAIN == N*128+1 and pc.LENGTH == 32


def data(reference):
    material = text.stories('data03', 0)
    raw, metadata = {}, {}
    for name, full in material.items():
        initial = full[:text.TRAIN]
        assert text.digest(initial) == reference['post'][name]['train']
        tail = full[128*LATE[name]:]
        fresh, removed = text.clean_probe(tail, {name:initial}, size=text.TRAIN)
        assert not text.matches(fresh, {name:initial})
        assert len(initial)==len(fresh)==text.TRAIN
        raw[name], raw['later'+name] = initial, fresh
        metadata[name] = dict(complete=text.digest(full), first=text.digest(initial),
            after=text.digest(fresh), skip=LATE[name], exclusion=removed)
    metadata['natural_overlap'] = [list(hit) for hit in text.matches(raw['H'], {'G':raw['G']})]
    return raw, metadata


def order(raw, seed):
    """All rows are independent excerpt inputs with one explicit context byte."""
    if seed is None:
        starts = np.arange(0, len(raw)-1, 128)
    else:
        te = pc.bc.f60.te
        starts = te.starts(len(raw), N//te.BATCH, seed).numpy().ravel()
    np.testing.assert_array_equal(np.sort(starts), np.arange(N)*128)
    rows = np.lib.stride_tricks.sliding_window_view(np.frombuffer(raw, np.uint8), 129)[starts]
    return rows, dict(seed=seed, starts=text.digest(starts.tobytes()), chain=text.digest(rows.tobytes()))


def arrange(raw, seed):
    sources, identity = {}, {}
    for i, source in enumerate(('G','H')):
        s = seed+i if seed is not None else None
        later = s+10 if s is not None else None
        drift = 2712+i if s is None else None
        for key, which, rng in ((source,source,s), ('later'+source,'later'+source,later),
                                ('drift'+source,'later'+source,drift)):
            sources[key], identity[key] = order(raw[which], rng)
    return sources, identity


def swap(rows):
    translated = rows.tobytes().translate(SWAP)
    assert translated.translate(SWAP) == rows.tobytes()
    return np.frombuffer(translated, dtype=np.uint8).reshape(rows.shape)


def suffix(sources, key):
    if key.endswith('-drift'):
        return sources['drift'+key[0]]
    if key in ('GG','HH'):
        return sources['later'+key[0]]
    if key in ('GX','HX'):
        return swap(sources['H' if key=='GX' else 'laterH'])
    assert key in ('GH','HG')
    return sources[key[1]]


def trace(detector, rows):
    """Only an external observer records row scores and current streak lengths."""
    record = np.zeros((len(rows), 2))
    for i, row in enumerate(rows):
        by_context = detector.observe(row)
        record[i, 0] = pc.bc.scores(by_context)[0]
        record[i, 1] = detector.streak[0]
    assert np.isfinite(record).all() and record.min() >= 0
    return record


def decide(target, first):
    if first is not None and first <= N:
        return 'premature'
    if not target:
        return 'quiet' if first is None else 'unwanted'
    if first is None:
        return 'missed'
    if first-31 <= N:
        return 'mixed'
    return 'late' if first > N+128 else 'detected'


def describe(key, detector, record, rows):
    target = key in ('GX','HX')
    values, counts = record.T
    first = detector.first
    threshold = float(detector.base.threshold[0])
    assert detector.t == 2*N and threshold == 1.5*values[512:1024].max()
    assert (counts[:1024] == 0).all()
    np.testing.assert_array_equal(values[1024:]>threshold, counts[1024:]>0)
    confirmed = np.flatnonzero(counts == 32)
    assert first == (int(confirmed[0])+1 if len(confirmed) else None)
    cuts = (0, N, N+128, 2*N)

    def block(a, b):
        peak = int(values[a:b].argmax())+a
        length = int(counts[a:b].argmax())+a
        return dict(peak=float(values[peak]), peak_row=peak+1, margin=float(values[peak]-threshold),
                    duration=int(counts[length]), duration_row=length+1 if counts[length] else None,
                    above=int((counts[a:b]>0).sum()))

    reason = decide(target, first)
    early = decide(target, first if first and first<=N+128 else None)
    return dict(target=target, drift=key.endswith('-drift'), chain=text.digest(rows.tobytes()),
        limit=threshold, first=first, start=first-31 if first else None,
        delay=first-N if first else None, remaining=2*N-first if first else 0,
        longest_false=int(counts[:N if target else 2*N].max()),
        blocks=[block(a,b) for a,b in zip(cuts,cuts[1:])],
        reason=reason, through128=early, passed=reason in ('quiet','detected'))


def stage(raw, name, base, previous, original, logs):
    seed = ORDERS[name]
    source, identity = arrange(raw, seed)
    earlier = {'ordered':'ordered','original':'shuffle2701'}.get(name)
    if earlier:
        for k in 'GH':
            assert identity[k]['starts'] == base['stages'][earlier]['order'][k]
    if name == 'original':
        assert seed == previous['seed']+1 and identity['H']['starts'] == previous['data']['order']
    # Suffix pairs share every position, including each excerpt's context.
    changed = {}
    for normal, altered in [('GH','GX'),('HH','HX')]:
        plain = suffix(source, normal)
        other = suffix(source, altered)
        np.testing.assert_array_equal(swap(other), plain)
        assert np.all((other!=plain) == ((plain==97)|(plain==101)))
        changed[altered] = int((plain[:,1:] != other[:,1:]).sum())
    cases = {}
    for k in 'GH':
        stem = pc.Alarm('All')
        prefix = trace(stem, source[k])
        logs[name+'-'+k+'-prefix'] = prefix
        if earlier and k=='G':
            for i, field in enumerate(('scores','streaks')):
                expected = original[earlier+'-GS-'+field][:N,0]
                np.testing.assert_array_equal(prefix[:,i], expected)
        for key in ARMS:
            if key[0] != k:
                continue
            rows = suffix(source, key)
            child = deepcopy(stem)
            after = trace(child, rows)
            assert stem.t == N and child.t == 2*N
            assert child.base.old.sum() == (2*N-64)*128 and child.base.recent.sum() == 8192
            np.testing.assert_array_equal(stem.base.threshold, child.base.threshold)
            logs[name+'-'+key+'-tail'] = after
            case = describe(key, child, np.vstack((prefix, after)), rows)
            cases[key] = case
            print(name, key, case['reason'], case['delay'], case['longest_false'], flush=True)
    return dict(order=identity, changed=changed, cases=cases,
                matched=all(c['passed'] for c in cases.values() if not c['drift']),
                drift=all(c['passed'] for c in cases.values() if c['drift']))


def experiment(args):
    verify = args.action == 'verify'
    if not verify:
        args.out.mkdir(parents=True, exist_ok=True)
        if any(args.out.iterdir()):
            raise FileExistsError('Use an empty output folder')
    for k, path in (('base',args.base/'summary.json'),('archive',args.base/'scores.npz'),
                    ('stories',args.stories/'summary.json')):
        assert text.digest(path.read_bytes()) == HASHES[k]
    base = json.loads((args.base/'summary.json').read_text())
    stories = json.loads((args.stories/'summary.json').read_text())
    assert stories['passed'] and base['recommended'] == 'All'
    assert base['script'] == text.digest(Path(pc.__file__).read_bytes())
    assert base['data'] == stories['data']['base']['base']
    raw, metadata = data(base['data'])
    logs = {}
    results = dict(script=text.digest(Path(__file__).read_bytes()), inputs=HASHES,
                   config=base['config'], held=base['length'], storage=base['storage'],
                   data=metadata, stages={})
    with np.load(args.base/'scores.npz', allow_pickle=False) as archive:
        for name in ORDERS:
            results['stages'][name] = stage(raw, name, base, stories, archive, logs)
    for group in ('matched', 'drift'):
        results[group] = all(x[group] for x in results['stages'].values())
    results['passed'] = results['matched'] and results['drift']
    if verify:
        assert json.loads((args.out/'summary.json').read_text()) == results
        with np.load(args.out/'scores.npz', allow_pickle=False) as saved:
            assert set(saved.files) == set(logs)
            for key in logs:
                np.testing.assert_array_equal(logs[key], saved[key])
        from check_transfer_alarm import audit
        audit(results, logs, args.out)
    else:
        pc.bc.f60.te.save_json(args.out, results)
        np.savez_compressed(args.out/'scores.npz', **logs)
    print('Verified' if verify else 'Saved', 'matched', results['matched'], 'drift', results['drift'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=['run','verify','page'])
    for key in ('out','stories','base'):
        cli.add_argument('--'+key, type=Path, required=True)
    args = cli.parse_args()
    if args.action == 'page':
        from transfer_alarm_page import render
        render(args.out)
    else:
        experiment(args)
