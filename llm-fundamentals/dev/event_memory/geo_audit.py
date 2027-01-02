"""F669 independent CPU verification using local 16-by-16 similarity matrices."""
import json
from pathlib import Path

import numpy as np


HELD = {8: (), 16: (), 32: (1,), 64: (2, 5)}
# Each of the eight F271 phrasings has one target phrasing per comparison.
# Within a scene every phrasing occurs twice, once per giver.
TARGETS = {
    'correct': (1, 0, 3, 2, 5, 4, 7, 6),
    'same': (2, 3, 0, 1, 0, 1, 0, 1),
    'opposite': (3, 2, 1, 0, 1, 0, 1, 0),
}


def check(ok, message):
    if not ok:
        raise ValueError(f'F669 audit: {message}')


def scenes(panel, k):
    """Index by meaning and syntax independently of serialization order."""
    giver, item, recipient = panel['y'].T
    pos, form = panel['pos'], panel['template']
    low, high = np.minimum(giver, recipient), np.maximum(giver, recipient)
    order = np.lexsort((giver, form, pos, item, high, low)).reshape(-1, 16)
    check(len(order) == 96 * 8 * (k // 8), 'scene count')
    for v in (low, high, item, pos):
        check(np.all(v[order] == v[order[:, :1]]), 'mixed scene')
    check(np.all(form[order] == np.repeat(np.arange(8), 2)), 'missing wording')
    check(np.all((giver < recipient)[order] == np.tile([True, False], 8)), 'missing reversal')
    context = panel['x'].reshape(len(pos), -1, 8)
    context[np.arange(len(pos)), pos] = 0
    check(np.all(context[order] == context[order[:, :1]]), 'background mismatch')
    return order, pos[order[:, 0]]


def compare(keys, order, roots=None):
    """Compare each query against both versions of each target phrasing."""
    width = 512 if roots is not None else 64
    check(keys.shape == (order.size, width) and keys.dtype == np.float32, 'key shape or type')
    gram = np.empty((len(order), 16, 16), dtype=np.float64)
    for start in range(0, len(order), 128):
        ix = order[start:start+128]
        x = keys[ix].astype(np.float64)
        norms = np.linalg.norm(x, axis=2, keepdims=True)
        check(np.all(abs(norms - 1) < 1e-6), 'invalid unit key')
        if roots is not None:
            raw = roots[ix].reshape(x.shape).astype(np.float64)
            raw /= np.linalg.norm(raw, axis=2, keepdims=True)
            check(np.allclose(x, raw, atol=1e-7, rtol=0), 'raw key disagrees with root')
        gram[start:start+len(ix)] = x @ x.swapaxes(1, 2)
    wins = {}
    query = np.arange(16)
    for name, templates in TARGETS.items():
        base = 2 * np.repeat(templates, 2)
        winner = gram[:, query, base + query % 2]
        foil = gram[:, query, base + 1 - query % 2]
        wins[name] = (winner - foil > 1e-8).reshape(-1, 4, 4)
    return wins


def totals(wins, pos, k):
    """A cell selects complete quartets, keeping the four decisions together."""
    scene, family = np.indices((len(pos), 4))
    location = pos[scene]
    masks = {'all': np.ones_like(scene, dtype=bool)}
    for i in range(k // 8):
        masks[f'pos{i}'] = location == i
    new = np.isin(location, HELD[k])
    for f in range(4):
        masks[f'f{f}_seen'] = (family == f) & ~new
        if HELD[k]:
            masks[f'f{f}_new'] = (family == f) & new
    result = {}
    for group, mask in masks.items():
        within = wins['correct'][mask]
        result[group] = dict(count=within.size, quartets=int(within.all(1).sum()),
                             **{key: int(v[mask].sum()) for key, v in wins.items()})
    return result


def audit(roots: Path, out: Path):
    reported = json.loads((out/'results.json').read_text())
    check(set(reported) == set(map(str, HELD)), 'depths')
    result = {}
    for k in HELD:
        table = result[str(k)] = {}
        with np.load(roots/f'study{k}.npz') as panel, np.load(out/f'keys{k}.npz') as keys:
            order, pos = scenes(panel, k)
            ref = reported[str(k)]
            check(set(keys.files) == ref.keys() == {'raw', 'copy', 'pair'}, 'arms')
            for arm in ref:
                wins = compare(keys[arm], order, panel['root'] if arm == 'raw' else None)
                rows = table[arm] = totals(wins, pos, k)
                check(rows.keys() == ref[arm].keys(), f'{k} {arm} groups')
                for group, scores in rows.items():
                    for field, count in scores.items():
                        check(ref[arm][group][field] == count,
                              f'{k} {arm} {group} {field} expected {count}')
    (out/'audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print('F669 audit passed', {k: row['pair']['all']['quartets'] for k, row in result.items()})
    return result
