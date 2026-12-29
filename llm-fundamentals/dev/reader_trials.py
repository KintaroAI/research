"""Frozen F141 trace adapter. Compare one share rule at a time on Error routes."""

import hashlib
import json

import numpy as np

from research_lab.pairs import charges, mix

MANIFEST = 'c07eaf8417017ff32ed48fbbfa15a882f0e7e761566185f16be1190aa0b1bb13'
SEEDS = ('2702', '2703')
DIRECTIONS = ('StoryToPlay', 'PlayToStory')


def authenticate(source):
    """Authenticate only the numeric streams we read. No checkpoints required."""
    manifest = (source.parent / 'results.sha256').read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST:
        raise ValueError('expected the published F141 manifest')
    expected = {name: digest for digest, name in
                (line.split(maxsplit=1) for line in manifest.decode().splitlines())}
    files = ['scores', 'schedule', *(f'{i:02}{s}' for i in range(96) for s in 'AB')]
    for stem in files:
        path = source / (stem + '.npz')
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected.get(f'{source.name}/{path.name}'):
            raise ValueError(f'unmatched F141 input {path}')


def score(source, predictor):
    authenticate(source)
    with np.load(source / 'scores.npz') as f:
        baseline = {k: f[k] for k in ('bpc', 'routes', 'splice_loss', 'splice_routes', 'forecasts')}
    routes = baseline['routes'][..., 2, :]
    joined = baseline['splice_routes'][:, :, 2]
    bits = np.empty(routes.shape)
    splices = np.empty(joined.shape)
    work = charges(routes, 32)
    np.testing.assert_array_equal(work, baseline['forecasts'][..., 2])
    busy = np.empty(96, int)
    for e in range(96):
        for lane, letter in enumerate('AB'):
            with np.load(source / f'{e:02}{letter}.npz') as z:
                busy[e] = z['busy'].item()
                outcomes = np.concatenate((z['raw'][64:, 32:], z['splice_raw'][None, 32:]))
            route = np.vstack((routes[e, lane], joined[e, lane]))
            equal = mix(outcomes, route)
            np.testing.assert_allclose(equal[:-1].mean(1), baseline['bpc'][e, lane, :, 2],
                                       rtol=0, atol=1e-9)
            np.testing.assert_allclose(equal[-1], baseline['splice_loss'][e, lane, 2],
                                       rtol=0, atol=1e-9)
            proposed = predictor(outcomes, route)
            if not np.isfinite(proposed).all() or proposed.shape != equal.shape:
                raise ValueError('invalid output from predictor')
            bits[e, lane], splices[e, lane] = proposed[:-1], proposed[-1]
    with np.load(source / 'schedule.npz') as z:
        # Only evaluation sees which stream or position was changed.
        groups = summarize(~z['play_A'], z['changed'][:, 64:], busy,
                           baseline, bits, splices, work)
    return groups, dict(bits=bits, splice_bits=splices, forecasts=work)


def row(ref, proposed, bills):
    return dict(n=len(proposed), Always=float(ref[:, 0].mean()),
                Second=float(ref[:, 1].mean()), Error=float(ref[:, 2].mean()),
                Reentry=float(proposed.mean()), saved=float(1-bills.mean()/256))


def summarize(mixed, changed, busy, baseline, bits, splices, work):
    mixed = mixed.astype(int)
    bpc = bits.mean(-1)
    masks = dict(First=changed & (changed.cumsum(1) == 1),
                 Later=changed & (changed.cumsum(1) > 1), Story=~changed,
                 Plain=np.ones_like(changed), Mixed=np.ones_like(changed))
    groups = {}
    indices = np.arange(len(mixed))
    for j, seed in enumerate((*SEEDS, 'all')):
        use = (indices//8 % 2 == j) | (seed == 'all')
        groups[seed] = {}
        for name, mask in masks.items():
            i, t = np.nonzero(mask & use[:, None])
            lane = 1-mixed if name == 'Plain' else mixed
            ix = i, lane[i], t
            groups[seed][name] = row(baseline['bpc'][ix], bpc[ix], work[ix])

    recovery = {}
    for name, lane, outgoing in zip(DIRECTIONS, [1-mixed, mixed], [busy, 1-busy]):
        ix = indices, lane
        ref = baseline['splice_loss'][ix][:, :, 32:].mean(-1)
        r = baseline['splice_routes'][ix][:, 2]
        candidate = splices[ix][:, 32:].mean(-1)
        bills = charges(r, 32)
        eligible = (r[:, 31] == outgoing) & (r[:, :31] == 2).any(1)
        returned = eligible & (r[:, 32:] == 2).any(1)
        recovery[name] = row(ref, candidate, bills)
        for label, sub in [('eligible', eligible), ('returned', returned)]:
            recovery[name][label] = row(ref[sub], candidate[sub], bills[sub])
    ix = indices, mixed, masks['First'].argmax(1)
    details = [dict(episode=i, seed=SEEDS[i//8 % 2], Error=float(baseline['bpc'][ix][i, 2]),
                    Reentry=float(bpc[ix][i])) for i in range(len(indices))]
    return dict(groups=groups, recovery=recovery, first_returns=details)


def run(source, out, predictor, decide):
    out.mkdir(parents=True, exist_ok=False)
    result, arrays = score(source, predictor)
    result['checks'] = decide(result['groups'], result['recovery'])
    result['pass'] = all(result['checks'].values())
    result['input_manifest'] = MANIFEST
    np.savez(out / 'scores.npz', **arrays)
    (out / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'first_returns'}, indent=2))


def compare(a, b):
    if (a / 'summary.json').read_bytes() != (b / 'summary.json').read_bytes():
        raise ValueError('different summary')
    with np.load(a / 'scores.npz') as x, np.load(b / 'scores.npz') as y:
        if set(x.files) != set(y.files):
            raise ValueError('different outputs')
        for k in x.files:
            np.testing.assert_array_equal(x[k], y[k])
    print('Identical scores, charges and summary on both F141 archives.')
