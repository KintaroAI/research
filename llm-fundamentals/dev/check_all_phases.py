"""Independent F00061 checks. Score by age from prefix sums, with no sequential lanes."""
import hashlib
import json

import numpy as np
import torch


def independent(rows):
    """Recompute each conditional probability from the raw bytes strictly before its row."""
    n = len(rows)
    assert rows.shape == (n, 129) and rows.dtype == np.uint8
    codes = np.where(rows == 32, 0, rows.astype(np.int64)-96)
    assert ((codes >= 0) & (codes <= 26)).all()
    # Index by the answer first. Each row has 128 within-excerpt transitions.
    ids = codes[:, 1:]*27 + codes[:, :-1]
    hist = np.zeros((n, 729), dtype=np.int32)
    np.add.at(hist, (np.arange(n)[:, None], ids), 1)
    prefix = np.zeros((n+1, 729), dtype=np.int32)
    np.cumsum(hist, axis=0, out=prefix[1:])
    np.testing.assert_array_equal(prefix.sum(axis=1), 128*np.arange(n+1))
    totals = prefix.reshape(n+1, 27, 27).sum(1)
    # Evaluate only observed transition types, then reweight by multiplicity.
    time, pair = np.nonzero(hist)
    source = pair % 27
    count = hist[time, pair]
    full = prefix[time, pair]
    mass = totals[time, source]
    ratio = (full+.5) / (mass+13.5)
    expected = np.zeros((n, 34), dtype=np.float64)
    expected[:, 0] = np.bincount(time, -count*np.log2(ratio), minlength=n)
    # At age a, the copy that saw a earlier rows was born after t-a rows.
    # Accumulate along diagonals of equal birth, independently of phase IDs.
    running = np.zeros(n)
    for a in range(16):
        active = time >= 128+a
        if not active.any():
            break
        t = time[active]
        start = t-a
        exact = prefix[start, pair[active]]
        context = totals[start, source[active]]
        multiplier = 512. / (128*start+729/2)
        numerator = (full[active]-exact) + multiplier*(exact+.5)
        denominator = (mass[active]-context) + multiplier*(context+13.5)
        estimate = numerator / denominator
        assert ((estimate > 0) & (estimate <= 1)).all()
        gain = np.bincount(t, count[active]*np.log2(estimate/ratio[active]), minlength=n)
        times = np.arange(128+a, n)
        births = times-a
        slot = births % 16
        running[births] += gain[times]
        expected[times, 1+slot] = gain[times]
        expected[times, 17+slot] = running[births]
    if n > 128:
        live = np.arange(128, n)[:, None] >= 128+np.arange(16)
        expected[128:, -1] = np.where(live, expected[128:, 17:33], -np.inf).max(1)
    return expected


def restore_source(train, key, seed, digest):
    # F60's first full permutation has one torch.randperm. Generate it directly.
    i = 'SGH'.index(key)
    raw = np.frombuffer(train[key], dtype=np.uint8)
    assert len(raw) == 6144*128+1
    order = np.arange(6144) if seed is None else torch.randperm(
        6144, generator=torch.Generator().manual_seed(seed+i)).numpy()
    assert hashlib.sha256((order*128).tobytes()).hexdigest() == digest
    return raw[order[:, None]*128+np.arange(129)]


def verify_case(train, name, tag, stage, metrics, logs):
    _, key, cut = tag.split('-')
    cut = int(cut)
    boundary = 6144 - cut
    assert boundary == metrics['current']['boundary']
    rows = [restore_source(train, k, stage['seed'], stage['order'][k]) for k in key]
    data = np.vstack((rows[0][:boundary], rows[1][:32]))
    truth = independent(data)
    actual = np.vstack((logs[name+'-'+key+'-prefix'][:boundary], logs[tag]))
    assert actual.shape == truth.shape == (boundary+32, 34)
    diff = float(np.max(np.abs(truth-actual)))
    assert diff <= 1e-7, (tag, diff)
    np.testing.assert_array_equal(truth[:, 17:] > 64, actual[:, 17:] > 64)
    for system, best in [('current', truth[:, -1]), ('two', truth[:, [17, 25]].max(1))]:
        row = metrics[system]
        triggered = best > 64
        first = int(triggered.argmax())+1 if triggered.any() else None
        latched = np.zeros(len(best), dtype=bool)
        if row['first'] is not None:
            latched[row['first']-1:] = True
        np.testing.assert_array_equal(np.logical_or.accumulate(triggered), latched)
        assert row['first'] == first
        assert row['delay'] == (first-boundary if first is not None else None)
        assert row['reason'] == ('missed' if first is None else 'premature'
                                 if first <= boundary else 'detected')
        assert row['passed'] == (first is not None and boundary < first <= boundary+32)
        assert abs(row['highest_before'] - best[:boundary].max()) <= 1e-7
        assert abs(row['highest_after'] - best[boundary:].max()) <= 1e-7
        if system == 'current' and first:
            slot = int(truth[first-1, 17:33].argmax())
            birth = max(t for t in range(first-15, first+1) if (t-1) % 16 == slot)
            assert row['birth'] == birth and row['age'] == first-birth+1
            assert row['slot'] == slot and abs(row['crossing'] - best[first-1]) <= 1e-7
    return diff, len(data)


def audit(train, report, logs, out):
    checks = [('original', 2701, 'SG'), ('shifted', 2751, 'SG'),
              ('confirm2781', 2781, 'SG'), ('confirm2791', 2791, 'SG'),
              ('ordered', None, 'SG'), ('stories', 2701, 'GH')]
    observed, log_keys = [], set()
    n, cases, maximum, previous = 0, 0, 0., True
    for name, seed, subjects in checks:
        if not previous and name in ('shifted', 'confirm2781', 'ordered'):
            break
        observed.append(name)
        stage = report['stages'][name]
        assert stage['seed'] == seed
        tags = {f'{name}-{k}-{cut}' for k in (subjects, subjects[::-1])
                for cut in range(16 if name == 'shifted' else 1)}
        assert set(stage['cases']) == tags
        log_keys.update(tags)
        log_keys.update(f'{name}-{k}-prefix' for k in (subjects, subjects[::-1]))
        for tag, row in stage['cases'].items():
            assert row['archived'] == (name in ('original', 'shifted'))
            delta, size = verify_case(train, name, tag, stage, row, logs)
            maximum = max(maximum, delta)
            n += size
            cases += 1
        assert stage['passed'] == all(v['current']['passed'] for v in stage['cases'].values())
        if name not in ('ordered', 'stories'):
            previous = previous and stage['passed']
        print('Independent audit', name, cases, 'cases, max error', maximum, flush=True)
    assert set(logs) == log_keys and list(report['stages']) == observed
    assert report['passed'] == previous
    result = dict(cases=cases, rows_including_shared_prefixes=n, max_error=maximum,
                  matching_prefixes=True, trajectory_columns=34)
    target = out/'audit.json'
    if target.exists():
        assert json.loads(target.read_text()) == result
    else:
        target.write_text(json.dumps(result, indent=2)+'\n')
