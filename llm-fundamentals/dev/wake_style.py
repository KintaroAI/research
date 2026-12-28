"""F136. Score only the two archived final F132 Twice arrays. No learning."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

PINS = {
    '2702': '8814a42e6590a4598b9f364cd15a134cb0ab24a9408d44467693cde6d1b83ab1',
    '2703': '92d3e92e99866cd44109ff673b2a3dd7f9f6fbe8a610a8e01034c4ac92a707c2',
}
RULES = ('Always', 'Agree', 'Prefix', 'Clock', 'Never')
ROW = np.dtype([('dual', 'u1'), ('kept', 'i1'), ('forecasts', '<u2'),
                ('wrong', '?'), ('bpc', '<f8')])
WIDTH = 506
LOG = np.log(2.0)


def replay(raw):
    """Return decisions in RULES order. Source and passage index are unavailable."""
    n = len(raw)
    if raw.shape != (n, 128, 2) or not np.isfinite(raw).all() or raw.min() < 0:
        raise ValueError('invalid nats')
    pre = raw[:, :32].sum(axis=1, dtype=np.float64).argmin(axis=1)
    # totals[:, k] includes exactly k scored characters. Use float64 throughout.
    totals = np.zeros((n, 97, 2))
    np.cumsum(raw[:, 32:], axis=1, dtype=np.float64, out=totals[:, 1:])
    lead = totals[:, 1:, 0] - totals[:, 1:, 1]
    won = np.where(pre[:, None] == 1, lead, -lead) >= 8 * LOG
    agree = np.where(won.any(1), 1 + won.argmax(1), 96)
    plans = ((96, 0), (agree, pre), (0, pre), (22, totals[:, 22].argmin(1)), (0, 0))
    result = np.empty((len(RULES), n), dtype=ROW)
    i = np.arange(n)
    for rule, row, (d, keep) in zip(RULES, result, plans, strict=True):
        seen = totals[i, d]
        # Equal-share sequential mixing through the crossing target telescopes.
        mixed = LOG - np.logaddexp(-seen[:, 0], -seen[:, 1])
        left = totals[:, -1] - seen
        row['bpc'] = (mixed + left[i, keep]) / (96 * LOG)
        row['dual'] = d
        row['kept'] = np.where(d == 96, -1, keep)
        row['wrong'] = left[i, keep] > left[i, 1 - keep]
        row['forecasts'] = 128 if rule == 'Never' else 160 + d
    return result


def describe(row, reference):
    excess = row['bpc'] - reference['bpc']
    n = len(row)
    cost = int(row['forecasts'].sum())
    return dict(n=n, bpc=float(row['bpc'].mean()), gap=float(excess.mean()),
                forecasts=cost, saved=1-cost/(256*n), dual=float(row['dual'].mean()),
                first=int((row['kept'] == 0).sum()), second=int((row['kept'] == 1).sum()),
                both=int((row['kept'] == -1).sum()), wrong=int(row['wrong'].sum()),
                wrong_gap=float(excess[row['wrong']].sum()/n),
                worst=1+int(excess.argmax()), worst_gap=float(excess.max()))


def summarize(rows):
    report = {}
    for name, row in zip(RULES, rows, strict=True):
        story, play = (describe(row[s], rows[0, s])
                       for s in (slice(None, WIDTH), slice(WIDTH, None)))
        total = story['forecasts'] + play['forecasts']
        saved = 1 - total/(256*len(row))
        quality = max(story['gap'], play['gap']) <= .03
        work = saved >= .15
        report[name] = dict(story=story, play=play, forecasts=total, saved=saved,
                            quality=quality, work=work, passed=quality and work,
                            rare_gap=(31*story['gap'] + play['gap'])/32,
                            rare_saved=(31*story['saved'] + play['saved'])/32)
    distance = abs(float(rows[1]['dual'].mean()) - 22)
    return dict(rules=report, clock_distance=distance, matched=distance <= 2)


def main(prior, out):
    if not __debug__:
        raise RuntimeError('Use assertions')
    cases = {}
    runs = []
    for seed, pin in PINS.items():
        path = prior / seed[-2:] / 'Fresh/Twice/test_16384.npy'
        if hashlib.sha256(path.read_bytes()).hexdigest() != pin:
            raise ValueError(f'F132 changed for {seed}')
        raw = np.load(path, allow_pickle=False)
        assert raw.shape == (2*WIDTH, 128, 2) and raw.dtype == np.float32
        runs.append(replay(raw))
        cases[seed] = summarize(runs[-1])
    summary = dict(inputs=PINS, cases=cases,
                   passed={k: all(c['rules'][k]['passed'] for c in cases.values()) for k in RULES})
    out.mkdir(parents=True, exist_ok=False)
    np.save(out/'rows.npy', np.stack(runs), allow_pickle=False)
    (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print('Both gates on both seeds', summary['passed'])


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
