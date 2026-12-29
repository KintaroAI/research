"""F159 CPU review. Regenerate starts, inputs and rates and audit all raw timings."""
from pathlib import Path
from statistics import median
import sys

import numpy as np
import torch

import crossed
from crossed_graph import digest, flat, write
import normalized_cost as cost

SHAPES = ((8, 2048), (2, 8192), (1, 16384), (1, 32768))
# Fixed shuffled order from random.Random(159).sample(ARMS, 4).
ORDER = ('Cross', 'Dense', 'Tree', 'Exact')
RATIOS = ('Dense/Tree', 'Exact/Cross', 'Dense/Exact', 'Tree/Cross', 'Dense/Cross')


def replay_inputs():
    """Independent of the GPU runner. No corpus files or training needed."""
    expected = {}
    ramp = (.0003*np.arange(1, 89)/1000).astype('<f4')
    for r in range(4):
        starts = {}
        for arm in ('Dense', 'Cross'):
            torch.manual_seed(1461+r)
            starts[arm] = cost.signature(flat(crossed.Reader(arm)))
        for b, t in SHAPES:
            rng = torch.Generator().manual_seed(1591+r)
            x = torch.randint(0, 256, (88, b, t+1), dtype=torch.uint8, generator=rng)
            batches = cost.signature(x)
            for arm in ORDER:
                dense = arm in ('Dense', 'Tree')
                expected[r, (b, t), arm] = dict(
                    seed=1461+r, byte_seed=1591+r, rates=cost.fingerprint(ramp), batches=batches,
                    initial=starts['Dense' if dense else 'Cross'],
                    parameters=3215872 if dense else 1643008)
    return expected


def audit(record, setup, expected):
    assert record['device'] == setup['device']
    assert 0 < record['seconds'] <= 600 - setup['seconds']
    keys = [(r, shape, arm) for r in range(4) for shape in SHAPES
            for arm in ORDER[r:]+ORDER[:r]]
    assert len(keys) == len(record['rows']) == len(expected) == 64
    work = 0
    results = {}
    for row, key in zip(record['rows'], keys, strict=True):
        repeat, shape, arm = key
        assert (row['round'], tuple(row['shape']), row['arm']) == key
        assert all(row[k] == v for k, v in expected[key].items())
        if not repeat:
            assert row['initial'] == setup['starts'][arm]
        assert row['steps'] == 88 and row['peak_bytes'] > 16*row['parameters']
        meter = np.asarray(row['meter'], dtype=np.float64)
        assert meter.shape == (88, 2) and np.isfinite(meter).all() and meter.min() > 0
        assert len(row['sample_ns']) == 5
        times = [row['startup_ns'], *row['sample_ns']]
        assert all(type(t) is int and t > 0 for t in times)
        work += sum(times)
        results[key] = row
    assert work < 1e9*record['seconds']
    return results


def aggregate(results):
    report = {}
    for b, t in SHAPES:
        arms, samples = {}, {}
        for arm in ORDER:
            rows = [results[r, (b, t), arm] for r in range(4)]
            times = [ns for row in rows for ns in row['sample_ns']]
            assert len(times) == 20
            samples[arm] = [median(row['sample_ns']) for row in rows]
            ms = median(times)/16e6
            arms[arm] = dict(ms=ms, by_round_ms=[ns/16e6 for ns in samples[arm]],
                             targets_per_second=b*t*1000/ms, parameters=rows[0]['parameters'],
                             startup_ms=median(row['startup_ns'] for row in rows)/1e6,
                             peak_MiB=max(row['peak_bytes'] for row in rows)/2**20)
        ratios = {}
        for label in RATIOS:
            left, right = label.split('/')
            ratios[label] = dict(overall=arms[left]['ms']/arms[right]['ms'],
                                 by_round=[x/y for x,y in zip(samples[left], samples[right], strict=True)])
        report[f'{b}x{t}'] = dict(targets=b*t, arms=arms, ratios=ratios)
    primary = report['2x8192']['ratios']['Dense/Tree']['by_round']
    verdict = 'pass' if min(primary) >= 1.25 else 'miss' if max(primary) < 1.25 else 'inconclusive'
    return dict(shapes=report, primary=primary, verdict=verdict)


def verify(out, prior):
    setup = cost.read(out/'setup.json')
    cost.admitted(setup, prior)
    record = cost.read(out/'timing.json')
    assert record['setup'] == digest(out/'setup.json')
    results = audit(record, setup, replay_inputs())
    report = aggregate(results)
    for shape, group in report['shapes'].items():
        print(shape, 'ms', {a: round(s['ms'], 3) for a, s in group['arms'].items()},
              'speed ratios', {k: round(v['overall'], 3) for k, v in group['ratios'].items()})
    print('Tree speed vs Dense, 2x8192', report['primary'], report['verdict'])
    report.update(setup=record['setup'], timing=digest(out/'timing.json'),
                  verifier=digest(Path(__file__)), observations=setup['observations'],
                  device=setup['device'], seconds=setup['seconds']+record['seconds'])
    write(out/'verified.json', report)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('F159 requires Python assertions enabled')
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
