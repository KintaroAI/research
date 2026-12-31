"""F500. Check removal of only the two intended blank lines and recompute outcomes."""
import sys
from pathlib import Path

import numpy as np

from audit257 import digest, load
import audit495 as first

SPEC = Path(__file__).resolve().parent.parent/'tasks/00488-recsa-linebreak.json'
eq = np.testing.assert_array_equal


def prior(args, cfg):
    folder = args[-1]
    r = load(folder/'verified.json')
    s = load(folder/'blocked.json')
    assert r['decision'] == 'blocked' and r['raw'] == digest(folder/'blocked.npz')
    assert r['control'] == digest(folder/'blocked.json')
    for n, f in zip([257, 258, 415, 423, 420, 431, 433, 435, 480, 495], (args[0], *args[4:]), strict=True):
        assert cfg[f'f{n}'] == digest(f/'verified.json')
    assert cfg['spec_sha256'] == digest(SPEC)
    assert load(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    for name, value in cfg['code'].items():
        assert digest(SPEC.parent.parent/'dev'/(name+'.py')) == value
    with np.load(folder/'blocked.npz') as z:
        arrays = dict(z)
    first.document(args[:-1], arrays)
    first.positive(args[:-1], arrays, s)
    return arrays


def reduced(old, new):
    # Locate the outer separators independently via the first and last newline.
    for name in first.PANELS:
        for key in ['labels', 'record', 'offset', 'size']:
            eq(new[name+key], old[name+key])
        eq(new[name+'cue'], old[name+'cue']-(2 if name == 'Near' else 0))
        eq(new[name+'q'], old[name+'q']-2)
        for i, pair in enumerate(old[name+'text']):
            q = old[name+'q'][i]
            other = new[name+'text'][i]
            for a, b in zip(pair, other, strict=True):
                line1, line2 = np.flatnonzero(a[:q] == 198)[[0, -1]]
                assert line1 == 139 and a[line1+1] == a[line2-1] == 198
                assert (a[118:line1] != 198).all() and (a[line2+1:q] != 198).all()
                eq(b, np.r_[a[:line1+1], a[line1+2:line2], a[line2+1:], 0, 0])
            cue = new[name+'cue'][i]
            if name == 'Blind':
                eq(other[0], other[1])
            else:
                eq(np.flatnonzero(other[0] != other[1]), [cue])
                eq(other[:, cue], new[name+'labels'][i])
                boundary = (q-2) - (q-2) % 128 - 512
                assert (cue < boundary) == (name == 'Long')


def outcomes(old, new, cfg):
    samples = np.random.default_rng(4952).integers(8, size=(5000, 8, 8))
    pairs = {}
    for reader in first.ARMS:
        for label in ('Short', 'Near', 'Blind', 'Old'):
            def wins(a):
                return (a[:, 0, 0] > a[:, 0, 1]) & (a[:, 1, 1] > a[:, 1, 0])
            baseline = new[reader+'Prior'+label]
            prior_ok = wins(baseline)
            changes = (prior_ok != wins(old[reader+label])).sum()
            assert cfg['old'][reader][label] == dict(wins=prior_ok.sum(), switched=changes)
            assert changes <= (1 if label == 'Old' else 2)
            if label == 'Old':
                continue
            if label == 'Blind':
                eq(baseline[:, 0], baseline[:, 1])
                eq(new[reader+label][:, 0], new[reader+label][:, 1])
            if label == 'Short':
                assert not prior_ok.any()
            recent, result = first.outcomes(new[reader+label])
            assert cfg['controls'][reader][label] == result
            differences = recent.astype(int)-prior_ok
            observed = cfg['changes'][reader][label]
            assert observed['gained'] == (differences == 1).sum()
            assert observed['lost'] == (differences == -1).sum()
            assert observed['rate'] == differences.mean()
            counts = sum(differences[j::8][samples[:, :, j]].sum(1) for j in range(8))
            eq(observed['bounds'], np.percentile(counts, [2.5, 97.5])/64)
        pairs[reader] = tuple(cfg['controls'][reader][x]['wins'] for x in ('Near', 'Short'))
    ok = min(a for a, _ in pairs.values()) >= 16
    anchor = any(pairs[k][0] >= 32 and pairs[k][1] >= 16 for k in first.ARMS[:4])
    assert cfg['checks'] == dict(all_near=ok, blind=True, global_anchor=anchor)
    return ok and anchor


def main(out, *args):
    result = load(out/'verified.json')
    cfg = load(out/'setup.json')
    assert result == load(out/'scores.json') and result['setup'] == digest(out/'setup.json')
    assert result['changes'] == cfg['changes'] and result['control'] == cfg['controls']
    assert cfg['archive'] == digest(out/'controls.npz')
    old = prior(args, cfg)
    with np.load(out/'controls.npz') as z:
        new = dict(z)
    reduced(old, new)
    passed = outcomes(old, new, cfg)
    assert passed == result['long_scored']
    if passed:
        assert result['raw'] == digest(out/'answers.npz')
        assert all(x['value'] == 0 for x in cfg['observations'])
        with np.load(out/'answers.npz') as z:
            raw = dict(z)
        for k, v in new.items():
            eq(raw[k], v)
        first.recount(result, raw)
    else:
        assert not (out/'answers.npz').exists()
        assert result['decision'] == 'blocked' and result['raw'] == cfg['archive']
        assert not any(k+'Long' in new for k in first.ARMS)
        assert any(x['group'] == 'anchors' and x['value'] > 0 for x in cfg['observations'])
    print('Assignment, two removed IDs, original and new controls, intervals and stop rule verified.')


if __name__ == '__main__':
    assert __debug__
    main(*map(Path, sys.argv[1:]))
