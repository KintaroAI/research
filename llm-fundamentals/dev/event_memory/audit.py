"""F668 independent CPU recount from the two serialized panels and predictions.

Only the spelling lists come from the authoring code. Recover event location,
wording and direction from the eight-piece clauses before checking any labels.
"""
from itertools import combinations, product
import json
from pathlib import Path
import re

import numpy as np


HELD = {8: (), 16: (), 32: (1,), 64: (2, 5)}
FORMS = tuple(map(re.compile, (
    rb' Then (?P<g>\w+) gave the (?P<o>\w+) to (?P<r>\w+)\.',
    rb' Then (?P<r>\w+) got the (?P<o>\w+) from (?P<g>\w+)\.',
    rb' Then (?P<g>\w+) handed the (?P<o>\w+) to (?P<r>\w+)\.',
    rb' Then (?P<r>\w+) received the (?P<o>\w+) from (?P<g>\w+)\.',
    rb' Then (?P<g>\w+) sent the (?P<o>\w+) to (?P<r>\w+)\.',
    rb' Then (?P<r>\w+) took the (?P<o>\w+) from (?P<g>\w+)\.',
    rb' Then (?P<g>\w+) gave (?P<r>\w+) the (?P<o>\w+) again\.',
    rb' (?P<r>\w+) was given the (?P<o>\w+) by (?P<g>\w+)\.',
)))


def check(condition, reason):
    if not condition:
        raise ValueError(f'F668 audit: {reason}')


def parse(x, pieces, people, objects):
    """Read every aligned leaf independently. Multiple or missing events abstain."""
    n, k = x.shape
    check(x.dtype.kind in 'iu' and x.min() >= 0 and x.max() < len(pieces), 'bad ID')
    # Parse repeated sentences only once. Keep the row and leaf of every match.
    leaves, inverse = np.unique(x.reshape(-1, 8), axis=0, return_inverse=True)
    labels = np.full((len(leaves), 4), -1, dtype=int)
    for i, ids in enumerate(leaves):
        text = b''.join(pieces[t] for t in ids)
        for f, pattern in enumerate(FORMS):
            m = pattern.fullmatch(text)
            if m:
                if (m['g'] != m['r'] and m['g'] in people and m['r'] in people
                        and m['o'] in objects):
                    labels[i] = (people[m['g']], objects[m['o']], people[m['r']], f)
                break
    blocks = labels[inverse.reshape(n, k // 8)]
    matched = blocks[:, :, 3] >= 0
    pos = matched.argmax(axis=1)
    event = blocks[np.arange(n), pos]
    event[matched.sum(axis=1) != 1] = -1
    return event[:, :3], event[:, 3], pos


def inspect_panel(data, split, k, vocab):
    train = split == 'train'
    pairs = [(a, b) for a, b in combinations(range(32), 2)
             if min(b-a, 32-b+a) in (range(1, 11) if train else range(11, 14))]
    positions = [i for i in range(k // 8) if not train or i not in HELD[k]]
    expected = set(product(pairs, range(8), range(2 if train else 4), positions))
    n = 4 * len(expected)
    x = data['x']
    check(x.shape == (n, k), f'{split}{k} shape')
    y, form, pos = parse(x, *vocab)
    check(np.all(form >= 0), 'not exactly one known transfer per original')
    pair = np.sort(y[:, [0, 2]], axis=1)
    family = form // 2
    flip = (y[:, 0] == pair[:, 1]).astype(int)
    fields = dict(y=y, template=form, pair=pair, pos=pos, family=family, flip=flip)
    for key, value in fields.items():
        stored = data[key]
        check(stored.dtype.kind in 'iub' and np.array_equal(stored, value),
              f'{split}{k} disagrees with text for {key}')
    check(np.all((2 * (form % 2) + flip).reshape(-1, 4) == np.arange(4)), 'quartet order')
    groups = [(tuple(pair[i]), y[i, 1], family[i], pos[i]) for i in range(0, n, 4)]
    check(set(groups) == expected, f'{split}{k} missing or repeated conditions')
    for col in (pair, y[:, 1], family, pos):
        block = col.reshape(n // 4, 4, -1)
        check(np.all(block == block[:, :1]), 'mixed quartet')
    context = x.copy().reshape(n, -1, 8)
    context[np.arange(n), pos] = 0
    context = context.reshape(-1, 4, k)
    check(np.all(context == context[:, :1]), 'filler changed within quartet')
    root = data['root']
    check(root.shape == (n, 2, 256) and root.dtype == np.float16, 'root encoding')
    for i in range(0, n, 8192):
        norms = np.linalg.norm(root[i:i+8192].astype(np.float32), axis=-1)
        check(np.all(np.abs(norms - 1) < .001), 'invalid unit vectors')
    # F263 Mean is causal. Events in the second half cannot change the first slot.
    late = root[:, 0].reshape(-1, 4, 256)[pos[::4] * 16 >= k]
    check(np.all(late == late[:, :1]), 'suffix altered prefix vector')
    info = dict(rows=n, pairs=len(pairs), quartets=len(expected), causal_checks=len(late))
    return info, y, family, pos


def recount(y, p, family, pos, k, reported):
    """Compute counts on independent pairs of actors, including every location."""
    check(p.shape == y.shape and p.dtype.kind in 'iu', 'prediction format')
    check(np.all(((p >= 0) & (p < [32, 8, 32])).all(1) | (p == -1).all(1)), 'invalid prediction')
    cells = {'all': np.ones(len(y), bool)}
    for i in range(k // 8):
        cells[f'pos{i}'] = pos == i
    for f in range(4):
        for where in ('seen', 'new'):
            loc = [i for i in range(k // 8) if (i in HELD[k]) == (where == 'new')]
            if loc:
                cells[f'f{f}_{where}'] = (family == f) & np.isin(pos, loc)
    check(set(cells) == set(reported), 'missing or extra scoring cells')
    # Ordered by increasing smaller actor ID, then larger actor ID.
    actor = np.sort(y[:, [0, 2]], axis=1)
    pair_id = actor[:, 0] * 32 + actor[:, 1]
    n_pairs = np.unique(pair_id).size
    draws = np.random.default_rng(680).integers(n_pairs, size=(2000, n_pairs))
    result = {}
    for group, mask in cells.items():
        a, b = y[mask], p[mask]
        ok = a == b
        right = ok.all(1)
        four = right.reshape(-1, 4)
        swapped = int((b[:, ::2] == a[:, 2::-2]).all(1).sum())
        exact = int(right.sum())
        item_only = int(ok[:, ::2].all(1).sum()) - exact
        values = dict(count=len(a), exact=exact, quartets=int(four.all(1).sum()),
                      by_field=ok.sum(0).tolist(), actor_first=int(four[:, :2].sum()),
                      recipient_first=int(four[:, 2:].sum()), swapped=swapped,
                      wrong_object=item_only, other_names=len(a)-exact-swapped-item_only)
        for key, v in values.items():
            check(reported[group][key] == v, f'{k} {group} {key} expected {v}')
        # Each pair has equal weight in every cell by the verified panel design.
        order = np.argsort(pair_id[mask])
        counts = right[order].reshape(n_pairs, -1).sum(1)
        bounds = np.percentile(counts[draws].sum(1), [2.5, 97.5]) / len(a)
        check(np.allclose(bounds, reported[group]['pair_interval'], rtol=0, atol=1e-12),
              f'{k} {group} pair interval')
        result[group] = dict(**values, abstained=int((b[:, 0] == -1).sum()))
    return result


def decide(tables):
    """Use integer comparisons so floor equality always passes."""
    tests = {}
    for k in (8, 16, 32):
        familiar = [v for g, v in tables[k].items() if g[:3] in ('f0_', 'f1_')]
        n = sum(v['count'] for v in familiar)
        hits = sum(v['exact'] for v in familiar)
        tests[f'familiar{k}'] = 100*hits >= (95 if k == 8 else 90)*n
        if k == 8:
            tests['four8'] = 40*sum(v['quartets'] for v in familiar) >= 9*n
    for f in (2, 3):
        row = tables[8][f'f{f}_seen']
        tests[f'held{f}'] = 5*row['exact'] >= 4*row['count']
    for f in range(4):
        for group in ('new', 'seen'):
            row = tables[64][f'f{f}_{group}']
            tests[f'{f}_{group}64'] = 4*row['exact'] >= 3*row['count']
            if group == 'new':
                tests[f'four{f}64'] = 20*row['quartets'] >= 3*row['count']
    return dict(passed=all(tests.values()), checks=tests)


def audit(out: Path, tok: Path):
    from .panel import NAMES, OBJECTS
    pieces = [bytes.fromhex(t) for t in json.loads((tok/'pieces.json').read_text())]
    people = {s.encode(): i for i, s in enumerate(NAMES)}
    objects = {s.encode(): i for i, s in enumerate(OBJECTS)}
    check((len(pieces), len(people), len(objects)) == (10000, 32, 8), 'vocabulary')
    vocab = pieces, people, objects
    results = json.loads((out/'results.json').read_text())
    decisions = json.loads((out/'decision.json').read_text())
    check({'direct', 'reverse', 'rule', 'shuffle'} <= decisions.keys(), 'missing arms')
    check(set(results) == set(map(str, HELD)), 'depths')
    panels, scores = {}, {arm: {} for arm in decisions}
    rng = np.random.default_rng(668)
    for k in HELD:
        for split in ('train', 'study'):
            key = f'{split}{k}'
            with np.load(out/f'{key}.npz') as data:
                info, y, family, pos = inspect_panel(data, split, k, vocab)
                panels[key] = info
                if split == 'study':
                    decoded = data['decoded']
                    check(decoded.shape == (len(y), k), 'decoded shape')
                    correct = data['x'] == decoded
                    event = correct.reshape(len(y), -1, 8)[np.arange(len(y)), pos]
                    info.update(tokens=int(correct.size), correct_tokens=int(correct.sum()),
                                intact_passages=int(correct.all(1).sum()),
                                intact_events=int(event.all(1).sum()))
                    rule = parse(decoded, *vocab)[0]
        with np.load(out/f'answers{k}.npz') as preds:
            check(set(preds.files) == decisions.keys() == results[str(k)].keys(), 'arm mismatch')
            p = preds['direct']
            check(np.array_equal(preds['rule'], rule), f'{k} grammar mismatch')
            check(np.array_equal(preds['reverse'], p.reshape(-1, 2, 3)[:, ::-1].reshape(p.shape)),
                  f'{k} wrong reversal')
            check(np.array_equal(preds['shuffle'], p[rng.permutation(len(p))]), f'{k} shuffle')
            for arm in scores:
                scores[arm][k] = recount(y, preds[arm], family, pos, k, results[str(k)][arm])
    for arm, tables in scores.items():
        check(decide(tables) == decisions[arm], f'{arm} decision')
    record = dict(panels=panels, decisions=decisions, scores=scores)
    (out/'audit.json').write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    print('F668 audit passed', {arm: d['passed'] for arm, d in decisions.items()})
    return record
