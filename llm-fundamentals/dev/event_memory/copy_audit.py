"""F672 CPU recount. Decode saved IDs without using the learned pointer or its scorer."""
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from .audit import HELD, decide, parse
from .panel import NAMES, OBJECTS


EXTRA = 'Tommy Benny Teddy Sammy Fred Andy Freddy Remy Peter Jerry Mimi Lisa'.split()
ARMS = ('local_words', 'local_context', 'e5_words', 'e5_context')
CONTROLS = ('writer', 'reverse', 'shuffle')


def check(ok, message):
    if not ok:
        raise ValueError(f'F672 audit: {message}')


def dictionary(words, pieces):
    """A single ID per spelling, with the space that precedes each word."""
    labels = {word.encode(): i for i, word in enumerate(words)}
    lookup = np.full(len(pieces), -1, dtype=int)
    ids = [pieces.index(b' ' + word) for word in labels]
    check(len(set(ids)) == len(words), 'ambiguous vocabulary')
    lookup[ids] = np.arange(len(ids))
    return labels, lookup


def panel(path, k, pieces, people, things, new):
    """Rebuild labels from each sentence and verify the complete set of quartets."""
    pairs = [ab for ab in combinations(range(len(people)), 2)
             if new or min(ab[1]-ab[0], 32-ab[1]+ab[0]) in (11, 12, 13)]
    groups = set(product(pairs, range(8), range(4), range(k//8)))
    n = 4 * len(groups)
    with np.load(path) as rows:
        x = rows['x']
        check(x.shape == (n, k), f'{path.name} size')
        y, form, pos = parse(x, pieces, people, things)
        check(np.all(form >= 0), 'ambiguous input event')
        pair = np.sort(y[:, ::2], axis=1)
        flip = (y[:, 0] == pair[:, 1]).astype(int)
        fields = dict(y=y, family=form//2, template=form, pair=pair, flip=flip, pos=pos)
        for name, v in fields.items():
            check(np.array_equal(v, rows[name]), f'{path.name} {name} inconsistent with words')
    check(np.all((2*(form % 2)+flip).reshape(-1, 4) == np.arange(4)), 'quartet order')
    keys = [(tuple(pair[i]), y[i, 1], form[i]//2, pos[i]) for i in range(0, n, 4)]
    check(set(keys) == groups, 'missing or duplicated groups')
    for v in (pair, y[:, 1], form//2, pos):
        check(np.array_equal(v[::4].repeat(4, axis=0), v), 'mixed quartet')
    return x, y, form//2, pos


def decode(path, x, y, pos, names, items):
    """Check the 12-byte message against the input and separately check provenance."""
    with np.load(path) as z:
        wire, index, saved = z['wire'], z['selected'], z['writer']
    check(index.shape == y.shape and index.dtype.kind in 'iu', 'selected format')
    check(index.min() >= 0 and index.max() < x.shape[1], 'selected outside passage')
    check(wire.dtype == np.uint8 and wire.shape == (*y.shape, 4), 'wire format')
    layout = np.dtype([('id', '<u2'), ('score', '<f2')])
    records = np.frombuffer(wire.tobytes(), dtype=layout).reshape(y.shape)
    check(np.isfinite(records['score']).all(), 'nonfinite selected score')
    ids = np.take_along_axis(x, index, axis=1)
    check(np.array_equal(records['id'], ids), 'wire and selected words disagree')
    clause = x.reshape(len(x), -1, 8)[np.arange(len(x)), pos]
    for j, table in enumerate((names, items, names)):
        matches = table[clause] == y[:, j, None]
        check(np.all(matches.sum(1) == 1), 'ambiguous target word in event')
    pred = np.column_stack([names[ids[:, 0]], items[ids[:, 1]], names[ids[:, 2]]])
    check(saved.dtype.kind in 'iu' and np.array_equal(saved, pred), f'{path} answer disagrees with ID')
    inside = index//8 == pos[:, None]
    correct = pred == y
    details = dict(all_inside=int(inside.all(1).sum()),
                   inside_exact=int((inside & correct).all(1).sum()),
                   right_outside=int((correct.all(1) & ~inside.all(1)).sum()),
                   correct_in_filler=((~inside) & correct).sum(0).tolist(),
                   invalid_by_field=(pred < 0).sum(0).tolist())
    return pred, details


def recount(y, p, family, pos, k, reported):
    """Count partial misses per field. An invalid word can leave two valid choices."""
    group = {'all': np.ones(len(y), bool)}
    group.update({f'pos{i}': pos == i for i in range(k//8)})
    new = np.isin(pos, HELD[k])
    for f in range(4):
        group[f'f{f}_seen'] = (family == f) & ~new
        if new.any():
            group[f'f{f}_new'] = (family == f) & new
    check(group.keys() == reported.keys(), 'scoring cells')
    pairs = np.sort(y[:, ::2], axis=1)
    ids = pairs[:, 0]*32 + pairs[:, 1]
    n = np.unique(ids).size
    sample = np.random.default_rng(680).integers(n, size=(2000, n))
    scores = {}
    for name, take in group.items():
        gold, answer = y[take], p[take]
        fields = gold == answer
        hits = fields.all(1)
        four = hits.reshape(-1, 4)
        swapped = int((answer[:, ::2] == gold[:, 2::-2]).all(1).sum())
        actors = int(fields[:, ::2].all(1).sum())
        total = int(hits.sum())
        counts = dict(count=len(gold), exact=total, quartets=int(four.all(1).sum()),
                      by_field=fields.sum(0).tolist(), actor_first=int(four[:, :2].sum()),
                      recipient_first=int(four[:, 2:].sum()), swapped=swapped,
                      wrong_object=actors-total, other_names=len(gold)-actors-swapped)
        for key, value in counts.items():
            check(reported[name][key] == value, f'{k} {name} {key} expected {value}')
        # The verified complete product gives each pair the same number of rows.
        by_pair = hits[np.argsort(ids[take])].reshape(n, -1).sum(1)
        bounds = np.percentile(by_pair[sample].sum(1), [2.5, 97.5])/len(gold)
        check(np.allclose(reported[name]['pair_interval'], bounds, rtol=0, atol=1e-12),
              f'{k} {name} bootstrap interval')
        scores[name] = counts
    return scores


def audit(roots: Path, out: Path, tok: Path, arms=ARMS):
    pieces = [bytes.fromhex(v) for v in json.loads((tok/'pieces.json').read_text())]
    old, names = dictionary(NAMES, pieces)
    extra, unseen = dictionary(EXTRA, pieces)
    things, items = dictionary(OBJECTS, pieces)
    check((len(old), len(extra), len(things)) == (32, 12, 8) and old.keys().isdisjoint(extra),
          'held names')
    panels = {}
    for k in HELD:
        for split in ('train', 'study'):
            with np.load(roots/f'{split}{k}.npz') as rows:
                check(np.all(unseen[rows['x']] < 0), 'new name in archived inputs')
        panels[k] = panel(roots/f'study{k}.npz', k, pieces, old, things, False)
    panels['new8'] = panel(out/'new8.npz', 8, pieces, extra, things, True)
    result = {}
    for arm in arms:
        folder = out/arm
        results = json.loads((folder/'results.json').read_text())
        results['new8'] = json.loads((folder/'extra.json').read_text())
        check(results.keys() == set(map(str, panels)), 'panel list')
        rng = np.random.default_rng(672)
        scores = {s: {} for s in CONTROLS}
        selection = {}
        for key, (x, y, family, pos) in panels.items():
            new = key == 'new8'
            path = folder/('new8.npz' if new else f'answers{key}.npz')
            pred, selection[key] = decode(path, x, y, pos, unseen if new else names, items)
            reverse = pred.reshape(-1, 2, 3)[:, ::-1].reshape(-1, 3)
            controls = dict(writer=pred, reverse=reverse, shuffle=pred[rng.permutation(len(y))])
            reported = results[str(key)]
            check(controls.keys() == reported.keys(), 'controls')
            for method, values in controls.items():
                scores[method][key] = recount(y, values, family, pos, x.shape[1], reported[method])
        decision = {s: decide(tables) for s, tables in scores.items()}
        check(decision == json.loads((folder/'decision.json').read_text()), f'{arm} gates')
        result[arm] = dict(decisions=decision, scores=scores, selection=selection)
    (out/'audit.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print("copy audit passed", {a: r['decisions']['writer']['passed'] for a,r in result.items()})
    return result
