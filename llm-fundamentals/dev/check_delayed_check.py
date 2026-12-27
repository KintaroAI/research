"""Independent F00066 audit from prefix histograms, without online snapshots."""
import json
import numpy as np

from check_all_phases import restore_source
from check_longer_comparison import recount


def reconstruct(rows):
    """Recover the live tests and later frozen score at each step from raw text."""
    n = len(rows)
    original = recount(rows)
    # Store raw pair counts in input-major order, including the context byte.
    symbols = np.where(rows == 32, 0, rows.astype(np.int64)-96)
    assert symbols.min() >= 0 and symbols.max() <= 26
    event_ids = 27*symbols[:, :-1]+symbols[:, 1:]
    observed = np.zeros((n, 729), dtype=np.int32)
    np.add.at(observed, (np.arange(n)[:, None], event_ids), 1)
    prefix = np.vstack((np.zeros((1, 729), dtype=np.int64), observed.cumsum(0)))
    np.testing.assert_array_equal(prefix.sum(1), np.arange(n+1)*128)
    scores = np.zeros((n, 32))
    lengths = np.zeros(n, dtype=int)
    frozen = np.zeros(n, dtype=bool)
    waiting = np.zeros(n, dtype=int)
    candidates = []
    for i in range(128, n):
        ages = np.arange(min(n-i, 32))
        seen = original[i+ages, ages]
        crossed = np.flatnonzero(seen > 64.)
        if not len(crossed):
            continue
        if i+32 <= n:
            frozen[i] = True
            waiting[i+31:i+95] += 1
            t = i+32
            slow = prefix[t]+.5
            prior = prefix[i]+.5
            fast = 512*(prior/prior.sum()) + (prefix[t]-prefix[i])
            p = (fast.reshape(27, 27)/fast.reshape(27, 27).sum(1, keepdims=True)).ravel()
            q = (slow.reshape(27, 27)/slow.reshape(27, 27).sum(1, keepdims=True)).ravel()
            np.testing.assert_allclose(p.reshape(27, 27).sum(1), 1., rtol=0, atol=1e-13)
            np.testing.assert_allclose(q.reshape(27, 27).sum(1), 1., rtol=0, atol=1e-13)
            # Sum the log-ratio for the actual 128 outcomes at every test row.
            check = event_ids[i+64:i+96]
            lengths[i] = len(check)
            scores[i, :len(check)] = np.log2(p[check]/q[check]).sum(1).cumsum()
        done = lengths[i] == 32
        candidates.append(dict(birth=i+1, crossing=i+int(crossed[0])+1,
            age_at_crossing=int(crossed[0])+1, peak=float(seen.max()), freeze=i+32,
            last=float(seen[-1]) if len(seen)==32 else None, test_start=i+65, deadline=i+96,
            length=int(lengths[i]), transfer=float(scores[i, -1]) if done else None,
            status=('confirmed' if scores[i, -1] > 64 else 'rejected') if done else 'pending'))
    return dict(learning=original, later=scores, lengths=lengths, opened=frozen, waiting=waiting), candidates


def check_case(rows, result, log, boundary):
    reference, candidates = reconstruct(rows)
    differences = {}
    for key in ('learning', 'later'):
        differences[key] = float(np.abs(reference[key]-log[key]).max())
        assert differences[key] < 1e-7
        np.testing.assert_array_equal(reference[key] > 64., log[key] > 64.)
    for key in ('lengths', 'opened', 'waiting'):
        np.testing.assert_array_equal(reference[key], log[key])
    for x, y in zip(candidates, result['candidates'], strict=True):
        assert x.keys() == y.keys()
        for key, val in x.items():
            if isinstance(val, float):
                assert abs(val-y[key]) < 1e-7
            else:
                assert val == y[key]
    # Independently put each confirmation back on the observed update clock.
    starts = np.flatnonzero(reference['later'][:, -1] > 64.)+1
    confirmations = starts+95
    first = int(confirmations[0]) if len(confirmations) else None
    assert first == result['first']
    assert result['delay'] == (first-boundary if first else None)
    assert result['first_birth'] == (int(starts[0]) if len(starts) else None)
    assert result['instant'] == min((r['crossing'] for r in candidates), default=None)
    late = confirmations[(starts <= boundary) & (confirmations > boundary)]
    fresh = confirmations[starts > boundary]
    assert result['late_false'] == len(late)
    assert result['first_late_false'] == (int(late[0]) if len(late) else None)
    assert result['first_new'] == (int(fresh[0]) if len(fresh) else None)
    assert result['comparisons'] == reference['lengths'].sum()
    assert result['peak_pending'] == reference['waiting'].max()
    reason = 'missed'
    if first:
        reason = 'premature' if first <= boundary else 'late_false' if first <= boundary+95 else 'detected'
    assert result['reason'] == reason
    assert result['passed'] == (reason == 'detected')
    for key, last, category in (('early_at_boundary', boundary, 0), ('early_at_end', len(rows), 0),
                                ('mixed', len(rows), 1), ('new', len(rows), 2)):
        counts = dict(crossed=0, confirmed=0, rejected=0, pending=0)
        for x in candidates:
            group = int(x['birth'] > boundary) + int(x['crossing'] > boundary)
            if group == category:
                counts['crossed'] += 1
                counts[x['status'] if x['deadline'] <= last else 'pending'] += 1
        assert result[key] == counts
    return differences


def audit(train, report, logs, out):
    stages = report['stages']
    expected = {'ordered': None}
    if stages['ordered']['passed']:
        expected.update(original=2701, trial2811=2811, trial2841=2841)
    assert set(expected) == set(stages)
    count = windows = attempts = 0
    maximum = dict(learning=0., later=0.)
    for name, seed in expected.items():
        stage = stages[name]
        assert stage['seed'] == seed and set(stage['cases']) == {'SG', 'GS'}
        sources = {k: restore_source(train, k, seed, stage['order'][k]) for k in 'SG'}
        for key, result in stage['cases'].items():
            rows = np.vstack((sources[key[0]], sources[key[1]][:128]))
            tag = name+'-'+key+'-'
            log = {k[len(tag):]: value for k, value in logs.items() if k.startswith(tag)}
            errors = check_case(rows, result, log, 6144)
            maximum = {k: max(v, errors[k]) for k, v in maximum.items()}
            count += len(rows)
            windows += len(result['candidates'])
            attempts += result['comparisons']
        assert stage['passed'] == all(v['passed'] for v in stage['cases'].values())
    assert report['passed'] == all(stage['passed'] for stage in stages.values())
    result = dict(rows=count, candidates=windows, frozen_comparisons=attempts,
                  max_error=maximum, identical_crossings=True, archived_rows=len(stages)*2*(6144+32))
    print('Independent audit', result, flush=True)
    target = out/'audit.json'
    if target.exists():
        assert json.loads(target.read_text()) == result
    else:
        target.write_text(json.dumps(result, indent=2)+'\n')
