"""F674 CPU audit of the primary confirmation and extra names, excluding stress tests."""
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from . import copy_audit as cp
from .audit import HELD, decide, parse
from .panel import FILLERS, NAMES, OBJECTS


EXTRA = 'Jake Sophie Nancy Nina Paul Alice Alex Henry David Jenny George Molly'.split()
BOUND = ('original', 'fresh')


def check(ok, message):
    if not ok:
        raise ValueError(f'F674 audit: {message}')


def pairs(lo, hi):
    return {(a, b) for a, b in combinations(range(32), 2) if lo <= min(b-a, 32-b+a) <= hi}


def verify_split(roots, k, vocab, unseen):
    """Recover the old transfer pairs from the original sentences, including training."""
    reserved = pairs(14, 16)
    for split, expected in [('train', pairs(1, 10)), ('study', pairs(11, 13))]:
        with np.load(roots/f'{split}{k}.npz') as panel:
            x = panel['x']
            check(np.all(unseen[x] < 0), f'extra name in {split}{k}')
            y, form, _ = parse(x, *vocab)
            check(np.all(form >= 0) and np.array_equal(y, panel['y']), f'{split}{k} roles')
            actors = np.sort(y[:, ::2], axis=1)
            check(np.array_equal(actors, panel['pair']), f'{split}{k} pairs')
            actual = set(map(tuple, actors))
            check(actual == expected and actual.isdisjoint(reserved), f'{split}{k} overlap')


def verify_background(x, pos, pieces):
    """Independently regenerate the sequence of filler words from the specified seed."""
    k = x.shape[1]
    leaves = k // 8
    actual = x.reshape(-1, 16, leaves, 8)
    rng = np.random.default_rng([674, k, 14])
    count = len(actual) * leaves
    form = rng.integers(len(FILLERS), size=count)
    actor = rng.integers(len(NAMES), size=count)
    item = rng.integers(len(OBJECTS), size=count)
    vocab = {piece: i for i, piece in enumerate(pieces)}
    phrases = []
    for f, a, o in product(FILLERS, NAMES, OBJECTS):
        words = f.format(a=a, o=o).removesuffix('.').split()
        phrases.append([vocab[b' '+w.encode()] for w in words] + [vocab[b'.']])
    table = np.array(phrases).reshape(len(FILLERS), len(NAMES), len(OBJECTS), 8)
    expected = table[form, actor, item].reshape(-1, 1, leaves, 8)
    filler = np.arange(leaves) != pos[::16, None]
    check(np.all((actual == expected).all(-1) | ~filler[:, None, :]),
          f'{k} background differs from seed 674 or across the 16 renderings')


def confirmation(path, k, vocab):
    expected = set(product(pairs(14, 16), range(8), range(k//8)))
    with np.load(path) as panel:
        x = panel['x']
        check(x.shape == (16*len(expected), k), f'{k} size')
        y, form, pos = parse(x, *vocab)
        pair = np.sort(y[:, ::2], axis=1)
        flip = (y[:, 0] == pair[:, 1]).astype(int)
        fields = dict(y=y, template=form, pair=pair, family=form//2, flip=flip, pos=pos)
        for key, value in fields.items():
            check(np.array_equal(value, panel[key]), f'{k} inconsistent {key}')
    check(np.all((2*form + flip).reshape(-1, 16) == np.arange(16)), f'{k} variant order')
    for v in (pair, y[:, 1], pos):
        check(np.array_equal(v[::16].repeat(16, axis=0), v), f'{k} mixed variants')
    groups = {(tuple(pair[i]), y[i, 1], pos[i]) for i in range(0, len(y), 16)}
    check(groups == expected, f'{k} missing or duplicate event')
    verify_background(x, pos, vocab[0])
    return x, y, form//2, pos


def stability(y, pos, original, fresh):
    """Distinguish persistent mistakes from changed answers that are still wrong."""
    a = (original == y).all(1)
    b = (fresh == y).all(1)
    same = (original == fresh).all(1)
    masks = {'all': np.ones(len(y), bool)}
    masks.update({f'pos{i}': pos == i for i in np.unique(pos)})
    result = {}
    for key, m in masks.items():
        result[key] = dict(count=int(m.sum()), both_right=int((m & a & b).sum()),
                           gained=int((m & ~a & b).sum()), lost=int((m & a & ~b).sum()),
                           both_wrong=int((m & ~a & ~b).sum()),
                           same_wrong_labels=int((m & ~a & same).sum()))
    return result


def audit(roots: Path, out: Path, tok: Path):
    pieces = [bytes.fromhex(p) for p in json.loads((tok/'pieces.json').read_text())]
    old, names = cp.dictionary(NAMES, pieces)
    extra, unseen = cp.dictionary(EXTRA, pieces)
    things, items = cp.dictionary(OBJECTS, pieces)
    check(len(old) == 32 and len(extra) == 12 and set(EXTRA).isdisjoint(NAMES + cp.EXTRA),
          'extra vocabulary')
    vocab = pieces, old, things
    panels = {}
    for k in HELD:
        verify_split(roots, k, vocab, unseen)
        panels[k] = confirmation(out/f'confirm{k}.npz', k, vocab)
    panels['new8'] = cp.panel(out/'new8.npz', 8, pieces, extra, things, True)
    result, predictions = {}, {}
    for arm in (*BOUND, 'local', 'e5'):
        folder = out/arm
        reported = json.loads((folder/'results.json').read_text())
        reported['new8'] = json.loads((folder/'extra.json').read_text())
        check(reported.keys() == set(map(str, panels)), 'panels')
        rng = np.random.default_rng(672)
        scores = {s: {} for s in cp.CONTROLS}
        selection = {}
        for key, (x, y, family, pos) in panels.items():
            new = key == 'new8'
            path = folder/('new8.npz' if new else f'answers{key}.npz')
            p, detail = cp.decode(path, x, y, pos, unseen if new else names, items)
            controls = dict(writer=p, reverse=p.reshape(-1, 2, 3)[:, ::-1].reshape(-1, 3),
                            shuffle=p[rng.permutation(len(p))])
            with np.load(path) as answers:
                check(answers['wire'].nbytes == len(x)*12, 'message size')
                leaf = answers['selected']//8
                same = (leaf == leaf[:, :1]).all(1)
                if arm in BOUND:
                    check(same.all(), f'{arm} {key} copied from multiple clauses')
                    predictions[arm, key] = p
                for method, values in controls.items():
                    if method in answers:
                        check(np.array_equal(answers[method], values), f'{arm} {key} {method}')
            provenance = {}
            from_target = (leaf == pos[:, None]).all(1)
            right = (y == p).all(1)
            for i in np.unique(pos):
                at = pos == i
                provenance[f'pos{i}'] = dict(all_inside=int((at & from_target).sum()),
                                            inside_exact=int((at & from_target & right).sum()),
                                            right_outside=int((at & ~from_target & right).sum()))
            selection[key] = dict(**detail, same_clause=int(same.sum()), bytes_per_record=12,
                                  by_position=provenance)
            table = reported[str(key)]
            check(table.keys() == controls.keys(), f'{arm} {key} controls')
            for method, values in controls.items():
                scores[method][key] = cp.recount(y, values, family, pos, x.shape[1], table[method])
        decisions = {s: decide(t) for s, t in scores.items()}
        check(decisions == json.loads((folder/'decision.json').read_text()), f'{arm} gates')
        result[arm] = dict(decisions=decisions, scores=scores, selection=selection)
    result['stability'] = {key: stability(y, pos, *(predictions[a, key] for a in BOUND))
                           for key, (_, y, _, pos) in panels.items()}
    result['confirmed'] = all(result[a]['decisions']['writer']['passed'] for a in BOUND)
    summary = json.loads((out/'confirmation.json').read_text())
    check(summary['passed'] == result['confirmed'], 'combined confirmation decision')
    for arm in (*BOUND, 'local', 'e5'):
        check(summary['decisions'][arm] == result[arm]['decisions']['writer'],
              f'{arm} summary differs from independent recount')
    (out/'audit.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print('F674 confirmation audit passed. Both writers qualified:', result['confirmed'])
    return result
