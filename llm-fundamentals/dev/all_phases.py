"""F00061. Start one causal local transition predictor per observed excerpt."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np

import transition_alarm as f60

BURN, PERIOD, THRESHOLD, MASS = 128, 16, 64., 512.
ORIGINAL = [0, 1, 9, 17, 25]
FILES = dict(summary='e7eb38014f0c6e47d47d3e7b8928ff397b9c398d78b061aae53e32e83838df28',
             scores='c73bb5a25f270e57d9e5db8d8d667009ed5db9f400bd8fe0c60130daf8051820')
CONFIG = dict(mass=MASS, length=PERIOD, threshold=THRESHOLD, burn=BURN)
COLUMNS = (['stable'] + [f'gain-{j}' for j in range(PERIOD)]
           + [f'sum-{j}' for j in range(PERIOD)] + ['current'])
STAGES = (('original',), ('shifted',), ('confirm2781', 'confirm2791'), ('ordered', 'stories'))


class Alarm:
    """One instance per stream. No source, boundary, order or training labels.

    Observe one 129-byte excerpt at a time. Return the best gain among active
    copies *now* and record the first crossing independently, in one-based rows.
    """
    def __init__(self):
        self.t = 0
        self.first = None
        self.counts = np.full((27, 27), .5)
        self.copies = np.zeros((PERIOD, 27, 27))
        self.gain = np.zeros(PERIOD)
        self.total = np.zeros(PERIOD)
        self.cost = 0.

    @property
    def active(self):
        return min(PERIOD, max(0, self.t - BURN))

    def observe(self, row: np.ndarray) -> float:
        if not isinstance(row, np.ndarray) or row.dtype != np.uint8 or row.shape != (129,):
            raise ValueError('Expected a one-dimensional array of 129 uint8 ASCII characters')
        if np.any(f60.LOOKUP[row] < 0):
            raise ValueError('Use ASCII lowercase letters and space')
        events = f60.pairs(row)
        self.cost = f60.bits(self.counts, events)
        self.t += 1
        active = self.active
        current = 0.
        if active:
            slot = (self.t - BURN - 1) % PERIOD
            self.copies[slot] = self.counts * (MASS/self.counts.sum())
            self.total[slot] = 0.
            # Every score uses the same 128 targets before any table learns.
            for j in range(active):
                self.gain[j] = self.cost - f60.bits(self.copies[j], events)
            self.total[:active] += self.gain[:active]
            current = float(self.total[:active].max())
            if self.first is None and current > THRESHOLD:
                self.first = self.t
            self.copies[:active] += events
        self.counts += events
        return current


def rows_seen(detector, rows):
    trace = np.empty((len(rows), len(COLUMNS)))
    for i, row in enumerate(rows):
        current = detector.observe(row)
        trace[i, 0] = detector.cost
        trace[i, 1:17] = detector.gain
        trace[i, 17:33] = detector.total
        trace[i, -1] = current
    assert np.isfinite(trace).all()
    assert detector.counts.sum() == .5*729 + detector.t*128
    return trace


def schedule(name):
    if name in STAGES[2]:
        return int(name[-4:]), ('SG', 'GS'), range(1)
    return f60.case(name)


def summary(trace, boundary):
    assert len(trace) == boundary + f60.TAIL
    fire = np.flatnonzero(trace > THRESHOLD)
    first = int(fire[0]+1) if len(fire) else None
    result = f60.decision(boundary, first)
    result.update(boundary=boundary, highest_before=float(trace[:boundary].max()),
                  highest_after=float(trace[boundary:].max()))
    return result


def describe(trace, boundary, detector):
    current = summary(trace[:, -1], boundary)
    assert detector.first == current['first'] and detector.t == len(trace)
    first = detector.first
    if first is not None:
        slot = int(trace[first-1, 17:33].argmax())
        age = (first-1-BURN-slot) % PERIOD + 1
        current.update(slot=slot, age=age, birth=first-age+1,
                       crossing=float(trace[first-1, -1]))
    return current


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def reference(base):
    assert digest(base/'summary.json') == FILES['summary']
    assert digest(base/'scores.npz') == FILES['scores']
    result = json.loads((base/'summary.json').read_text())
    assert result['script'] == digest(Path(f60.__file__))
    assert result['config'] == CONFIG
    assert result['columns'] == ['slow', 'gain0', 'gain1', 'sum0', 'sum1']
    return result


def stage(name, training, reference, prior):
    seed, orders, cuts = schedule(name)
    rows, order = f60.batches(training, seed)
    shared = reference['stages'].get(name)
    if shared:
        assert order == shared['order']
    values, measured = {}, {}
    for key in orders:
        # Run the familiar stream once up to the earliest cut, then branch
        # at each of the 16 possible boundaries. Copies include clocks and
        # pre-existing alarms. The detector itself never receives a cut.
        prefix = Alarm()
        source, change = rows[key[0]], rows[key[1]][:f60.TAIL]
        seen = 0
        scores = np.empty((f60.N, len(COLUMNS)))
        for cut in reversed(cuts):
            tag = f'{name}-{key}-{cut}'
            boundary = f60.N-cut
            scores[seen:boundary] = rows_seen(prefix, source[seen:boundary])
            seen = boundary
            detector = deepcopy(prefix)
            tail = rows_seen(detector, change)
            whole = np.concatenate((scores[:boundary], tail))
            current = describe(whole, boundary, detector)
            old = whole[:, ORIGINAL]
            two = summary(old[:, 3:].max(1), boundary)
            if shared:
                archived = prior[tag]
                np.testing.assert_array_equal(old, archived)
                assert archived.tobytes() == old.tobytes()
                assert shared['cases'][tag] == two
            measured[tag] = dict(current=current, two=two, archived=bool(shared))
            values[tag] = tail
        assert seen == f60.N
        values[f'{name}-{key}-prefix'] = scores
    if shared:
        assert set(shared['cases']) == set(measured)
    metrics = dict(seed=seed, cases=measured, order=order,
                   passed=all(x['current']['passed'] for x in measured.values()))
    print(name, {k: x['current']['delay'] for k, x in measured.items()}, flush=True)
    return metrics, values


def experiment(base, out, verify):
    if not verify:
        out.mkdir(exist_ok=True, parents=True)
        if any(out.iterdir()):
            raise FileExistsError('Use an empty output folder')
    reference_data = reference(base)
    train, _, meta = f60.text.corpora()
    assert reference_data['data'] == meta
    detector = Alarm()
    storage = {name: value.nbytes for name, value in vars(detector).items()
               if isinstance(value, np.ndarray)}
    report = dict(script=digest(Path(__file__)), source=FILES, data=meta, config=CONFIG,
                  storage=storage, columns=COLUMNS, stages={})
    traces = {}
    with np.load(base/'scores.npz', allow_pickle=False) as recorded:
        for group in STAGES:
            for name in group:
                row, logs = stage(name, train, reference_data, recorded)
                report['stages'][name] = row
                traces.update(logs)
            if not all(report['stages'][name]['passed'] for name in group):
                break
    report['passed'] = all(report['stages'].get(name, {}).get('passed', False)
                           for group in STAGES[:3] for name in group)
    if verify:
        assert report == json.loads((out/'summary.json').read_text())
        with np.load(out/'scores.npz', allow_pickle=False) as archive:
            assert set(archive.files) == set(traces)
            for k, v in traces.items():
                np.testing.assert_array_equal(archive[k], v)
        from check_all_phases import audit
        audit(train, report, traces, out)
    else:
        f60.te.save_json(out, report)
        np.savez_compressed(out/'scores.npz', **traces)
    print('Verified' if verify else 'Saved', 'shuffled verdict', report['passed'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=['run', 'verify', 'page'])
    for field in ('base', 'out'):
        cli.add_argument('--'+field, type=Path, required=True)
    args = cli.parse_args()
    if args.action == 'page':
        from all_phases_page import render
        render(args.out)
    else:
        experiment(args.base, args.out, args.action == 'verify')
