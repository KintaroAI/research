"""F00066. Require a 32-excerpt winner to predict a fresh block after a gap."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

import longer_comparison as f63
from longer_comparison import f60, short

AGE, WAIT, TEST = 32, 32, 32
LIMIT = 64.
N, TAIL = 6144, 128
assert f63.AGE == AGE and short.THRESHOLD == LIMIT and f60.N == N and f60.TAIL == 32
STAGES = (('ordered',), ('original', 'trial2811', 'trial2841'))
SOURCE = dict(summary='99540e1b0a3876e1c71b3d4154dd71600bf42ad1b81df51cf7649c8b65500ead',
              scores='6ada5e394165535077065d2968910ac9a7fe66d422bff86f6107409e4963de38')


@dataclass
class Frozen:
    slow: np.ndarray
    fast: np.ndarray
    total: float = 0.


class Alarm:
    """No labels, boundary or replay buffer. Only live tables and pending comparisons."""
    def __init__(self):
        self.live = f63.Alarm()
        self.crossed = np.zeros(AGE, dtype=bool)
        self.pending = {}
        self.first = None

    def observe(self, row: np.ndarray):
        """Return just this row's comparison outputs for a separate recorder."""
        if not isinstance(row, np.ndarray) or row.shape != (129,) or row.dtype != np.uint8:
            raise ValueError('Expected 129 uint8 ASCII characters')
        self.live.observe(row)
        t = self.live.t
        if t <= short.BURN:
            return None, []
        newest = (t-short.BURN-1) % AGE
        self.crossed[newest] = False
        self.crossed |= self.live.savings > LIMIT
        # The live and frozen forecasts are independent. The frozen tables
        # never consume live counts or text beyond their own test outcomes.
        observed = f60.pairs(row) if self.pending else None
        results = []
        for birth, frozen in list(self.pending.items()):
            age = t-birth+1
            if age <= AGE+WAIT:
                continue
            assert age <= AGE+WAIT+TEST
            frozen.total += f60.bits(frozen.slow, observed) - f60.bits(frozen.fast, observed)
            results.append((birth, frozen.total))
            if age == AGE+WAIT+TEST:
                if self.first is None and frozen.total > LIMIT:
                    self.first = t
                del self.pending[birth]
        oldest = (newest+1) % AGE
        opened = None
        if t >= short.BURN+AGE and self.crossed[oldest]:
            opened = t-AGE+1
            # Snapshot after both have learned the copy's final excerpt.
            self.pending[opened] = Frozen(self.live.counts.copy(), self.live.copies[oldest].copy())
        assert len(self.pending) <= WAIT+TEST
        return opened, results


def trace(rows):
    alarm = Alarm()
    # Histories below belong solely to the observer. Candidate arrays are
    # indexed by birth row minus one. Training columns are ordered by age.
    learning = np.zeros((len(rows), AGE))
    later = np.zeros((len(rows), TEST))
    opened = np.zeros(len(rows), bool)
    lengths = np.zeros(len(rows), np.uint8)
    waiting = np.zeros(len(rows), np.uint8)
    for i, row in enumerate(rows):
        start, scores = alarm.observe(row)
        slots = (i-short.BURN-np.arange(AGE)) % AGE
        learning[i] = alarm.live.savings[slots]
        waiting[i] = len(alarm.pending)
        if start is not None:
            assert not opened[start-1] and i+1 == start+AGE-1
            opened[start-1] = True
        for birth, gain in scores:
            j = birth-1
            assert opened[j] and i == j+AGE+WAIT+int(lengths[j])
            later[j, lengths[j]] = gain
            lengths[j] += 1
    assert np.isfinite(learning).all() and np.isfinite(later).all()
    assert alarm.live.counts.sum() == 729*.5+128*len(rows)
    return alarm, dict(learning=learning, later=later, opened=opened,
                       lengths=lengths, waiting=waiting)


def candidates(log):
    """Follow each provisional copy on its own timeline, including pending ones."""
    training = log['learning']
    rows, offsets = np.nonzero(training > LIMIT)
    starts = np.unique(rows-offsets)
    expected = starts[starts+AGE <= len(training)]
    np.testing.assert_array_equal(expected, np.flatnonzero(log['opened']))
    records = []
    for j in starts.tolist():
        n = min(len(training)-j, AGE)
        seen = training[j+np.arange(n), np.arange(n)]
        crossing = int(np.flatnonzero(seen > LIMIT)[0])
        length = int(log['lengths'][j])
        assert length == min(TEST, max(0, len(training)-j-AGE-WAIT))
        later = log['later'][j, :length]
        done = length == TEST
        passed = done and float(later[-1]) > LIMIT
        records.append(dict(birth=j+1, crossing=j+crossing+1, age_at_crossing=crossing+1,
                            peak=float(seen.max()), freeze=j+AGE, last=float(seen[-1]) if n==AGE else None,
                            test_start=j+AGE+WAIT+1, deadline=j+AGE+WAIT+TEST, length=length,
                            transfer=float(later[-1]) if done else None,
                            status='confirmed' if passed else 'rejected' if done else 'pending'))
    return records


def judge(boundary, end, records):
    confirmed = [r for r in records if r['status'] == 'confirmed']
    first = confirmed[0] if confirmed else None
    first_step = first['deadline'] if first else None
    if not first or first_step > end:
        reason = 'missed'
    elif first_step <= boundary:
        reason = 'premature'
    elif first['birth'] <= boundary:
        reason = 'late_false'
    else:
        reason = 'detected'

    def count(pool, last):
        accepted = sum(r['deadline'] <= last and r['status'] == 'confirmed' for r in pool)
        rejected = sum(r['deadline'] <= last and r['status'] == 'rejected' for r in pool)
        return dict(crossed=len(pool), confirmed=accepted, rejected=rejected,
                    pending=len(pool)-accepted-rejected)

    early = [r for r in records if r['crossing'] <= boundary]
    mixed = [r for r in records if r['birth'] <= boundary < r['crossing']]
    new = [r for r in records if r['birth'] > boundary]
    late = [r for r in confirmed if r['birth'] <= boundary < r['deadline']]
    fresh = [r for r in confirmed if r['birth'] > boundary]
    return dict(passed=reason == 'detected', reason=reason, first=first_step,
                first_birth=first['birth'] if first else None,
                delay=first_step-boundary if first else None,
                early_at_boundary=count(early, boundary), early_at_end=count(early, end),
                mixed=count(mixed, end), new=count(new, end),
                late_false=len(late), first_late_false=late[0]['deadline'] if late else None,
                first_new=fresh[0]['deadline'] if fresh else None)


def storage():
    a = Alarm()
    fixed = sum(v.nbytes for v in vars(a.live).values() if isinstance(v, np.ndarray))
    return dict(active=fixed, flags=a.crossed.nbytes, per_pending=2*a.live.counts.nbytes,
                max_pending=WAIT+TEST)


def run_case(rows, old, reference):
    detector, log = trace(rows)
    same = log['learning'][:len(old)]
    assert len(old) == N+32 and same.shape == old.shape and same.dtype == old.dtype
    assert same.tobytes() == old.tobytes()
    previous = reference['current']
    assert f63.compare(same, N, previous['first']) == reference
    records = candidates(log)
    result = judge(N, N+TAIL, records)
    crossings = [r['crossing'] for r in records]
    assert min(crossings, default=None) == detector.live.first
    assert result['first'] == detector.first
    assert sum(r['status'] == 'pending' and r['freeze'] <= len(rows) for r in records) == len(detector.pending)
    assert max(log['waiting']) <= WAIT+TEST
    result.update(instant=detector.live.first, archived=previous['first'],
                  peak_pending=int(log['waiting'].max()), comparisons=int(log['lengths'].sum()),
                  candidates=records)
    return result, log


def experiment(args):
    verify = args.action == 'verify'
    if not verify:
        args.out.mkdir(parents=True, exist_ok=True)
        if any(args.out.iterdir()):
            raise FileExistsError('Use an empty folder')
    assert short.digest(args.base/'summary.json') == SOURCE['summary']
    assert short.digest(args.base/'scores.npz') == SOURCE['scores']
    reference = json.loads((args.base/'summary.json').read_text())
    assert reference['script'] == short.digest(Path(f63.__file__))
    train, _, meta = f60.text.corpora()
    assert reference['data'] == meta
    report = dict(data=meta, source=SOURCE, script=short.digest(Path(__file__)),
                  storage=storage(), rows=N, tail=TAIL, stages={})
    logs = {}
    with np.load(args.base/'scores.npz', allow_pickle=False) as old:
        for group in STAGES:
            for name in group:
                seed, directions, cuts = f63.schedule(name)
                assert list(cuts) == [0] and directions == ('SG', 'GS')
                base = reference['stages'][name]
                streams, order = f60.batches(train, seed)
                assert order == base['order'] and seed == base['seed']
                cases = {}
                for key in directions:
                    tag = f'{name}-{key}'
                    previous = np.vstack((old[tag+'-prefix'], old[tag+'-0']))
                    rows = np.vstack((streams[key[0]], streams[key[1]][:TAIL]))
                    stats, arrays = run_case(rows, previous, base['cases'][tag+'-0'])
                    cases[key] = stats
                    logs.update({tag+'-'+k: v for k, v in arrays.items()})
                    print(tag, {k: v for k, v in stats.items() if k != 'candidates'}, flush=True)
                report['stages'][name] = dict(seed=seed, order=order, cases=cases,
                                              passed=all(r['passed'] for r in cases.values()))
            if not all(report['stages'][n]['passed'] for n in group):
                break
    report['passed'] = all(report['stages'].get(name, {}).get('passed', False)
                           for group in STAGES for name in group)
    if verify:
        assert json.loads((args.out/'summary.json').read_text()) == report
        with np.load(args.out/'scores.npz', allow_pickle=False) as saved:
            assert set(saved.files) == set(logs)
            for k, v in logs.items():
                np.testing.assert_array_equal(saved[k], v)
        from check_delayed_check import audit
        audit(train, report, logs, args.out)
    else:
        f60.te.save_json(args.out, report)
        np.savez_compressed(args.out/'scores.npz', **logs)
    print('Verified' if verify else 'Saved', 'decision', report['passed'], flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=['run', 'verify', 'page'])
    for name in ('out', 'base'):
        cli.add_argument('--'+name, type=Path, required=True)
    a = cli.parse_args()
    if a.action == 'page':
        from delayed_check_page import render
        render(a.out)
    else:
        experiment(a)
