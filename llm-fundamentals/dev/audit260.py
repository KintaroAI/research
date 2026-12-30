"""F260. CPU recount of transfer events from exact token bytes and transmitted vectors."""
from collections import Counter
from itertools import permutations, product
from pathlib import Path
import sys

import numpy as np

from audit257 import digest, load
from audit259 import _serialization
import subword_events as events


HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00248-subword-events.json'
ARMS = ('Mean', 'Vector', 'Hard')
ORDERS = ('same_order', 'opposite_order')


def _grammar(groups):
    """Generate an exact byte-piece lookup independently of the scorer's ID parser."""
    names = {name for a, b, _ in groups for name in (a, b)}
    items = {item for _, _, item in groups}
    lookup = {}
    for (a, b), obj in product(permutations(names, 2), items):
        for i, clause in enumerate((
                f'Then {a} gave the {obj} to {b}',
                f'Then {b} got the {obj} from {a}',
                f'Then {a} handed the {obj} to {b}',
                f'Then {b} received the {obj} from {a}')):
            key = tuple((' '+word).encode() for word in clause.split()) + (b'.',)
            assert key not in lookup
            lookup[key] = ((a, obj, b), i)
    return lookup


def independent(panel, vectors, decoded, center, result):
    """Assert primary point estimates using only group labels, piece bytes and saved outputs."""
    assert decoded.shape == panel.ids.shape and decoded.dtype.kind in 'iu'
    assert vectors.shape[:-1] == decoded.shape[:-1] + (2,)
    assert np.isfinite(vectors).all()
    primary = 'raw' if center is None else 'centered'
    assert result['primary'] == primary
    x = vectors.astype(np.float64)
    if center is not None:
        assert center.shape == x.shape[-2:] and np.isfinite(center).all()
        x -= center
    x = x.reshape(len(panel.groups), 4, 2, -1)
    grammar = _grammar(panel.groups)

    def parse(row):
        if any(i < 0 or i >= len(panel.pieces) for i in row):
            return None, None
        return grammar.get(tuple(panel.pieces[i] for i in row), (None, None))

    totals = {order: Counter() for order in ORDERS}
    valid = direct = exact = reversed_hits = 0
    for g, (a, b, obj) in enumerate(panel.groups):
        truth = ((a, obj, b), (b, obj, a))
        answers = {}
        for t, d in product(range(4), range(2)):
            assert parse(panel.ids[g, t, d]) == (truth[d], t)
            answer, frame = parse(decoded[g, t, d])
            answers[t, d] = answer
            valid += answer is not None
            direct += answer == truth[d]
            reversed_hits += answer == truth[1-d]
            exact += answer == truth[d] and frame == t

        # Compare against candidate directions 0 and 1 in a fixed physical order.
        # Derive the order stratum from the actual source names at the first position.
        for q, d in product(range(4), range(2)):
            query = x[g, q, d]
            for r in ((2, 3) if q < 2 else (0, 1)):
                same = panel.ids[g, q, d, 1] == panel.ids[g, r, d, 1]
                count = totals['same_order' if same else 'opposite_order']
                count['n'] += 1
                count['both'] += all(answers[r, j] == truth[j] for j in (0, 1))
                candidates = x[g, r]
                norms = np.linalg.norm(query)*np.linalg.norm(candidates, axis=1)
                if not norms.all():
                    count['ties'] += 1
                    continue
                left, right = candidates @ query / norms
                if abs(left-right) <= 1e-9:
                    count['ties'] += 1
                    continue
                near = int(right > left)
                count['win'] += near == d
                count['joint'] += near == d and answers[r, near] == truth[d]
                count['near'] += answers[r, near] == truth[d]
                count['far'] += answers[r, 1-near] == truth[d]

    n = 8*len(panel.groups)
    assert result['direct']['valid'] == valid/n
    assert result['direct']['invalid_count'] == n-valid
    assert result['direct']['event'] == direct/n
    assert result['direct']['exact_span'] == exact/n
    assert result['direct']['reversed_event'] == reversed_hits/n
    totals['all'] = totals[ORDERS[0]] + totals[ORDERS[1]]
    for key, c in totals.items():
        row = result['retrieval'][key]
        m = c['n']
        assert row['comparisons'] == m == (2*n if key == 'all' else n)
        assert result[primary][key]['strict'] == c['win']/m
        assert result[primary][key]['tied'] == c['ties']/m
        assert row['both_unpacked'] == c['both']/m
        assert row['near_match'] == c['near']/m and row['far_match'] == c['far']/m
        assert row['half_credit']['estimate'] == (2*c['win']+c['ties'])/(2*m)
        assert row['joint']['estimate'] == c['joint']/m
        assert row['near_minus_far']['estimate'] == (c['near']-c['far'])/m


def passes(result):
    for order in ORDERS:
        row = result['retrieval'][order]
        half = row['half_credit']
        if not (half['estimate'] >= .60 and half['ci95'][0] > .50 and
                row['near_minus_far']['ci95'][0] > 0):
            return False
    return True


def _arm(panel, path, name, result):
    with np.load(path, allow_pickle=False) as raw:
        decoded, vectors, center = raw['decoded'], raw['vectors'], raw['center']
        codes, wire = raw['codes'], raw['wire']
    n = 8*len(panel.groups)
    assert decoded.dtype == np.int64 and decoded.shape == panel.ids.shape
    assert decoded.min() >= 0 and decoded.max() < len(panel.pieces)
    assert vectors.dtype == np.float32 and vectors.shape == (n//8, 4, 2, 2, 256)
    assert center.dtype == np.float64 and center.shape == (2, 256)
    hard = name == 'Hard'
    assert wire.dtype == np.uint8 and wire.shape == (n, 3 if hard else 1024)
    if hard:
        assert codes.dtype == np.int64 and codes.shape == (n//8, 4, 2, 2)
        assert codes.min() >= 0 and codes.max() < 4096
    else:
        assert not codes.size
        codes = None
    _serialization(wire, vectors.reshape(n, 2, 256), codes.reshape(n, 2) if hard else None)
    seen = {}
    for packet, row in zip(wire, decoded.reshape(n, 8), strict=True):
        assert seen.setdefault(packet.tobytes(), row.tobytes()) == row.tobytes()
    independent(panel, vectors, decoded, center, result)
    assert result == events.score(panel, vectors, decoded, center=center, codes=codes,
                                  seed=260, draws=5000), name
    return passes(result)


def audit(out, f257, f259, cache):
    record = load(out/'verified.json')
    assert record == load(out/'scores.json') and record['setup'] == digest(out/'setup.json')
    setup, spec = load(out/'setup.json'), load(SPEC)
    assert setup['spec_sha256'] == digest(SPEC)
    assert spec['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    assert '3090' in setup['device']
    assert {'audit260','audit259','audit257','subword_events','subword_events_run'} <= set(setup['code'])
    for name, expected in setup['code'].items():
        assert expected == digest(HERE/(name+'.py'))
    gates = spec['input']+spec['control']+spec['measurement']
    for gate, actual in zip(gates, setup['observations'], strict=True):
        assert gate['group'] == actual['group'] and gate['metric'] == actual['metric']
        assert actual['count'] >= gate['min_count']
        assert gate['op'] == '==' and gate['limit'] == actual['value']
    source, frozen = load(f257/'verified.json'), load(f259/'verified.json')
    assert source == load(f257/'scores.json') and source['decision'] == 'success'
    assert frozen == load(f259/'scores.json')
    assert source['setup'] == digest(f257/'setup.json')
    assert frozen['setup'] == digest(f259/'setup.json')
    assert setup['f259'] == digest(f259/'verified.json')
    old = load(f259/'setup.json')
    assert old['f257'] == setup['f257'] == digest(f257/'verified.json')
    for name, expected in old['code'].items():
        assert expected == digest(HERE/(name+'.py'))
    assert source['splits']['validation']['sha'] == digest(f257/'validation.bin')
    assert set(record['arms']) == set(record['raw']) == set(setup['weights']) == set(ARMS)
    panels = events.build(f257, cache)
    assert setup['panels'] == {key:p.audit for key, p in panels.items()}
    assert setup['controls'] == {key:events.qualify(p) for key, p in panels.items()}
    panel = panels['report']
    assert panel.audit['groups'] == 527 and panel.audit['pairs'] == 66
    assert panel.audit['excluded_by_split'] == dict(train=1, validation=0, report=0)
    winners = []
    for name in ARMS:
        assert setup['weights'][name] == frozen['updates'][name]['weights'] == digest(f259/(name+'.pt'))
        path = out/(name+'.npz')
        assert record['raw'][name] == digest(path)
        if _arm(panel, path, name, record['arms'][name]):
            winners.append(name)
    assert record['decision'] == ('success' if winners else 'negative')
    print('F260 CPU recount passed', record['decision'], 'qualifying arms', winners)


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 5
    audit(*map(Path, sys.argv[1:]))
