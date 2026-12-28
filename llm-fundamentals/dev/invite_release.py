"""F138. Apply F137 invitations ahead of F136 decisions without recalibration on probes."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from wake_style import LOG, replay

RULES = ('Always', 'Rouse', 'Agree', 'Prefix', 'Rouse + Agree', 'Rouse + Prefix')
PIN = '2c9a3c32c9703e4d6b2263fddb2c4ddf11269a3537f9be8f855e0aaa8d7f075a'


def invite(wins, history, prefixes):
    """Use exactly the same information as F137. History includes losing passages."""
    assert wins.shape == (1024,) and history.shape == (1024, 32, 2)
    busy = int(wins.sum() > 512)
    prior = history[:, :, busy].mean(axis=1, dtype=float)/LOG
    threshold = float(prior.mean() + prior.std(ddof=1))
    current = prefixes[:, :, busy].mean(axis=1, dtype=float)/LOG
    return busy, threshold, current > threshold


def combine(raw, busy, calls):
    """The three conditional methods share their skip path and otherwise use F136."""
    base = replay(raw)
    rows = base[[0, 0, 1, 2, 1, 2]]
    # Offline unused-reader comparisons enter only the diagnostic wrong field.
    suffix = raw[:, 32:].sum(1, dtype=float)
    alone = rows[0].copy()
    alone['dual'] = 0
    alone['forecasts'] = 128
    alone['kept'] = busy
    alone['bpc'] = suffix[:, busy]/(96*LOG)
    alone['wrong'] = suffix[:, busy] > suffix[:, 1-busy]
    for j in (1, 4, 5):
        rows[j, ~calls] = alone[~calls]
    return rows


def measures(x, ref, rouse, conditional):
    gap = x['bpc']-ref['bpc']
    release = x['bpc']-(rouse if conditional else ref)['bpc']
    return dict(bpc=float(x['bpc'].mean()), gap=float(gap.mean()),
                release=float(release.mean()), forecasts=int(x['forecasts'].sum()),
                dual=int(x['dual'].sum()), both=int((x['kept'] == -1).sum()),
                lost=int(x['wrong'].sum()))


def summarize(rows):
    rules = {}
    for i, name in enumerate(RULES):
        item = rules[name] = {}
        for style, s in (('story', slice(506)), ('play', slice(506, None))):
            item[style] = measures(rows[i, s], rows[0, s], rows[1, s], name.startswith('Rouse'))
        cost = int(rows[i]['forecasts'].sum())
        safe = max(item[s]['gap'] for s in ('story', 'play')) <= .03
        cheap = cost*100 <= 65*256*1012
        item.update(cost=cost, saved=1-cost/(256*1012), quality=safe, work=cheap, passed=safe and cheap)
    return rules


def main(prior, out):
    manifest, cases, tracks = [], {}, []
    for trial in range(12):
        label = f'{trial:02}'
        folder = prior/label/f'0{2+trial%2}'/'Fresh/Twice'
        for key in ('test_16384.npy', 'trace.npz'):
            path = folder/key
            manifest.append(f'{sha256(path.read_bytes()).hexdigest()}  ./{path.relative_to(prior)}\n')
        test = np.load(folder/'test_16384.npy')
        with np.load(folder/'trace.npz') as z:
            live, updates = z['online'][-1024:], z['updates'][-1024:]
        assert test.shape == (1012, 128, 2) and test.dtype == np.float32
        assert np.isfinite(live).all() and live.min() >= 0 and np.isin(updates, [0, 1]).all()
        busy, cutoff, call = invite(updates, live[:, :32], test[:, :32])
        rows = combine(test, busy, call)
        tracks.append(rows)
        cases[label] = dict(busy=busy, threshold=cutoff, story_calls=int(call[:506].sum()),
                            play_calls=int(call[506:].sum()), rules=summarize(rows))
    assert sha256(''.join(manifest).encode()).hexdigest() == PIN
    counts = {k: sum(c['rules'][k]['passed'] for c in cases.values()) for k in RULES}
    out.mkdir(parents=True, exist_ok=False)
    np.save(out/'rows.npy', np.stack(tracks), allow_pickle=False)
    summary = dict(cases=cases, passes=counts)
    (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print('Trials passing both gates', counts)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    main(*map(Path, sys.argv[1:]))
