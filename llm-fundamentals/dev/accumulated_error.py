"""Check a cumulative warning on the paired errors recorded by F00090."""

import argparse
from collections import Counter, deque
from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np

import personal_alarm as previous
from pair_alarm import digest, require

FIELDS = ('mean', 'scale', 'z', 'counter', 'winner', 'fallback')
LEVEL, DRIFT, LIMIT = 16., .5, 4.
EXPECTED = {
    'summary.json': 'c027dbf9c582f1aed1f70e85c508382bcd54954d08d2c9ff58703b2bcbabf9db',
    'traces.npz': '10ef695914b9b69e49c770fdf94996ffb867d8947b31c265f8fc14de487b210d'
}


class WarningState:
    """Only the two losses enter. No order, source, visit clock or test score."""

    def __init__(self):
        self.pending = deque()
        self.history = [deque(maxlen=128) for _ in range(2)]
        self.pooled = deque(maxlen=128)
        self.step = 0
        self.counter = 0.
        self.first = None

    def read(self, live, saved):
        if not all(math.isfinite(x) and x >= 0 for x in (live, saved)):
            raise ValueError('Expected finite nonnegative losses')
        winner = int(saved < live)
        loss = min(live, saved)
        self.step += 1
        # Hold back the four positions defining the F90 comparison window.
        self.pending.append((winner, loss))
        if len(self.pending) == 5:
            who, old = self.pending.popleft()
            self.pooled.append(old)
            self.history[who].append(old)
        if len(self.pooled) < 128:
            return (0.,)*len(FIELDS)
        fallback = len(self.history[winner]) < 128
        ref = self.pooled if fallback else self.history[winner]
        mean = sum(ref)/128
        scale = max(.1/3, math.sqrt(sum((x-mean)**2 for x in ref)/128))
        z = max(-LIMIT, min(LIMIT, (loss-mean)/scale))
        self.counter = max(0., self.counter + z - DRIFT)
        if self.first is None and self.counter >= LEVEL:
            self.first = self.step
        return mean, scale, z, self.counter, winner, int(fallback)


def measure(key, state, raw, reference):
    offset = state.step
    require(raw.shape == (reference['n'], len(previous.FIELDS)), 'Bad input dimensions')
    require(offset == reference['offset'], 'Different clock')
    values = np.array([state.read(float(x), float(y)) for x, y in raw[:, :2]])
    # The recorded limits independently specify each selected location and scale.
    eligible = values[:, 1] > 0
    selected = raw[np.arange(len(raw)), 3 + values[:, 4].astype(int)]
    np.testing.assert_allclose(selected[eligible], (values[:, 0]+3*values[:, 1])[eligible],
                               rtol=0, atol=1e-12)
    require(int(eligible.sum()) == reference['scored'], 'Bad warmup')
    relative = state.first-offset if state.first is not None else None
    timing, grades = previous.outcomes(relative, reference['damage'])
    evidence = np.flatnonzero(values[:, 3] >= LEVEL)
    first_local = int(evidence[0])+1 if len(evidence) else None
    require(timing == 'preempted' or relative == first_local, 'Incorrect first alarm')
    if key in previous.QUIET:
        expected = timing == 'silent'
    elif key in previous.SWAPPED:
        expected = timing == 'early'
    else:
        expected = None
    peak = int(values[:, 3].argmax())
    return values, dict(n=len(raw), offset=offset, first=relative, timing=timing,
                        grades=grades, peak=float(values[peak, 3]), at=peak+1,
                        fallback=int(values[:, 5].sum()), evidence=first_local,
                        damage=reference['damage'], expected=expected,
                        old_first=reference['personal']['first'])


def results(cases):
    failures = [k for k, row in cases.items() if row['expected'] is False]
    io = sum(cases['io-'+o]['timing']=='early' for o in previous.ORDERS)
    stress = [cases[k+'-'+o] for k in previous.STRESS for o in previous.ORDERS]
    counts = {str(c): dict(Counter(row['grades'][str(c)] for row in stress)) for c in previous.CUTS}
    reliable = {c: not failures and set(stats)=={'hit', 'quiet'} for c, stats in counts.items()}
    return dict(failed_controls=failures, io_early=io, progress=not failures and io==2,
                counts=counts, reliable=reliable)


def calculate(source):
    hashes = {name: digest(source/name) for name in EXPECTED}
    require(hashes == EXPECTED, 'Use the published F00090 inputs')
    initial = json.loads((source/'summary.json').read_text())
    require(tuple(initial['fields']) == previous.FIELDS, 'Unknown reference fields')
    cases, traces, prefixes = {}, {}, {}
    with np.load(source/'traces.npz', allow_pickle=False) as z:
        for key in previous.CASES:
            for order in previous.ORDERS:
                name = key+'-'+order
                if key in previous.PREFIX:
                    state = WarningState()
                    prefixes[name] = state
                else:
                    parent = ('67' if key.startswith('85') else '64')+'-'+order
                    state = deepcopy(prefixes[parent])
                traces[name], cases[name] = measure(key, state, z[name], initial['cases'][name])
                if key == 'H':
                    np.testing.assert_array_equal(traces[name], traces['68-'+order][:512])
        require(set(cases)==set(initial['cases'])==set(z.files), 'Incomplete paths')
    return dict(inputs=hashes, fields=FIELDS, level=LEVEL, drift=DRIFT, limit=LIMIT,
                cases=cases, previous=initial['results']['personal'], results=results(cases)), traces


def make_page(out):
    summary = json.loads((out/'summary.json').read_text())
    # One small row per excerpt. Full precision remains in the archived arrays.
    with np.load(out/'traces.npz', allow_pickle=False) as z:
        chart = {k: z[k].round(6).tolist() for k in z.files}
    page = Path(__file__).with_name('accumulated_error.html.in').read_text()
    page = page.replace('__SUMMARY__', json.dumps(summary, allow_nan=False))
    page = page.replace('__CHART__', json.dumps(chart, separators=(',', ':'), allow_nan=False))
    (out/'comparison.html').write_text(page)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('run', 'page'))
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    a = parser.parse_args()
    if a.action == 'page':
        make_page(a.out)
        return
    a.out.mkdir(exist_ok=True, parents=True)
    require(not any(a.out.iterdir()), 'Start in an empty output directory')
    summary, traces = calculate(a.source)
    np.savez_compressed(a.out/'traces.npz', **traces)
    (a.out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print(json.dumps(summary['results'], indent=2))


if __name__ == '__main__':
    main()
