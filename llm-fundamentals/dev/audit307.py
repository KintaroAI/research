"""F307. Independent CPU check of routes and text at every physical branch address."""
from hashlib import sha256
from itertools import permutations
from pathlib import Path
import sys

import numpy as np

from audit257 import digest, load

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00295-subword-descent.json'
MODELS = ('Both', 'Mean', 'Next')
ROUTES = ('Expanded', 'Greedy', 'Told', 'RandomHalf', 'Retyped', 'Stored', 'Uniform')
ORDERS = tuple(permutations(range(4)))
# In each order, the query stays in family order. Find its destination slot.
SLOT = np.array([[order.index(family) for family in range(4)] for order in ORDERS])
_rng = np.random.default_rng(2901)
DRAWS = np.hstack([_rng.choice(np.arange(i, 42, 2), size=(5000, 21)) for i in (0, 1)])
equal = np.testing.assert_array_equal


def close(x, y):
    np.testing.assert_allclose(x, y, atol=1e-12, rtol=0, equal_nan=False)


def bounds(x):
    assert x.shape == (42,) and np.isfinite(x).all()
    return np.percentile(x[DRAWS].mean(1), [2.5, 97.5])


def interval(x, record):
    # Every row contributes its 24 permutations and eight queries together.
    assert x.shape == (42, 2, 24, 4)
    scores = x.mean((1, 2, 3))
    close(scores, record['episodes'])
    close(scores.mean(), record['estimate'])
    close(bounds(scores), record['ci95'])
    return scores


def inputs(out, f257, f263, f284, f289, f290, f303):
    cfg, result = load(out/'setup.json'), load(out/'verified.json')
    assert result == load(out/'scores.json') and result['setup'] == digest(out/'setup.json')
    task = load(SPEC)
    assert digest(SPEC) == cfg['spec_sha256'] and digest(SPEC.with_suffix('.md')) == task['plan_sha256']
    for key, h in cfg['code'].items():
        assert digest(HERE/(key+'.py')) == h
    for g, v in zip(task['input']+task['control']+task['measurement'], cfg['observations'], strict=True):
        assert v['group'] == g['group'] and v['metric'] == g['metric'] == 'errors'
        assert v['count'] >= g['min_count'] and v['value'] == g['limit'] == 0 and g['op'] == '=='
    for n, p in [(257, f257), (263, f263), (284, f284), (289, f289), (290, f290), (303, f303)]:
        assert digest(p/'verified.json') == cfg[f'f{n}']
        prior = load(p/'verified.json')
        assert prior == load(p/'scores.json') and prior['setup'] == digest(p/'setup.json')
        if n == 257:
            for k, h in load(p/'setup.json')['artifacts'].items():
                assert digest(p/k) == h
            assert digest(p/'validation.bin') == prior['splits']['validation']['sha']
        if n == 263:
            assert digest(p/'Mean.pt') == prior['updates']['Mean']['weights']
        if n in (284, 289):
            name = 'Next' if n == 284 else 'Both'
            assert digest(p/(name+'.pt')) == prior['training'][name]['weights']
            assert digest(p/(name+'-val.npz')) == prior['raw'][name+'-val']
        if n == 290:
            assert digest(p/'panel.npz') == prior['raw']['panel']
    earlier = load(f303/'setup.json')
    for field in ('f257', 'f263', 'f284', 'f289', 'f290', 'panel'):
        assert cfg[field] == earlier[field]
    for name in MODELS:
        assert cfg['frozen'][name] == earlier['frozen'][name]
        assert cfg['centers'][name][0] == earlier['centers'][name]
        root = name if name == 'Mean' else name+'Root'
        for key in (name, root, name+'-read'):
            assert digest(f303/(key+'.npz')) == prior['raw'][key]
    assert set(result['raw']) == set(result['arms']) == set(MODELS)
    for k, h in result['raw'].items():
        assert digest(out/(k+'.npz')) == h
    return result, prior


def panel(f257, f290):
    expected = load(f290/'setup.json')['panel']
    pieces = [bytes.fromhex(x) for x in load(f257/'pieces.json')]
    with np.load(f290/'panel.npz') as f:
        assert {k:sha256(np.ascontiguousarray(x)).hexdigest() for k, x in f.items()} == expected
        rows, positions = f['ids'][:2], f['pos']
        assert rows.shape == (2, 336, 16) and rows.max() < 10000
        equal(rows[0, np.arange(336), positions], np.tile(f['markers'], 42))
        equal(rows[1, np.arange(336), positions], np.full(336, pieces.index(b' pet')))
        equal(rows[0] != rows[1], np.arange(16) == positions[:, None])
        equal(positions//8, (np.arange(336)//8+np.arange(336)//4 % 2) % 2)
    for family in range(4):
        equal(np.bincount(SLOT[:, family]), [6]*4)
        equal(np.bincount(SLOT[:, family]//2), [12]*2)
    assert len(set(ORDERS))*42*2 == 2016
    rows = rows.reshape(2, 42, 2, 4, 16)
    # Materialize all expected sources independently of their encoded nodes.
    order = np.asarray(ORDERS)
    joined = rows[:, :, ::-1][:, :, :, order].reshape(2, 42, 2, 24, 64)
    for i, perm in enumerate(ORDERS):
        for slot, family in enumerate(perm):
            equal(joined[:, :, :, i, slot*16:(slot+1)*16], rows[:, :, ::-1, family])
    return rows, positions.reshape(42, 2, 4), joined


def values(wire):
    assert wire.shape[-1] == 1024 and wire.dtype == np.uint8
    z = np.ascontiguousarray(wire).view('<f2').astype('f8')
    assert np.isfinite(z).all()
    assert np.max(np.abs(np.linalg.norm(z.reshape(-1, 256), axis=1)-1.)) < .001
    return z


def normalized(wire, mean):
    x = values(wire)-mean
    return x / np.maximum(np.sqrt((x*x).sum(-1, keepdims=True)), 1e-30)


def weights(scores):
    winner = scores >= np.max(scores, axis=-1, keepdims=True)-1e-9
    return winner/winner.sum(-1, keepdims=True)


def choose(scores, halves, target=SLOT):
    """For each query, compute its vote on its true position in this order."""
    i, j = np.indices(target.shape)
    ordinary = weights(scores)[i, j, target]
    hop = weights(halves)[i, j, target//2]
    within = weights(scores.reshape(*scores.shape[:2], 2, 2))[i, j, target//2, target%2]
    return ordinary, hop, within


def consistent(messages, descendants):
    # Repeated packet bytes at a given height cannot depend on branch address.
    flat = descendants.reshape(messages.size//1024, -1)
    seen = {}
    for j, row in enumerate(messages.reshape(-1, 1024)):
        other = seen.setdefault(row.tobytes(), j)
        if j != other:
            equal(flat[j], flat[other])


def check_wires(a, name, f303):
    expected = dict(query=(2, 42, 2, 4), root=(2, 42, 2, 24),
                    half=(2, 42, 2, 24, 2), child=(2, 42, 2, 24, 4), retyped=(2, 42, 2, 24, 4))
    for key, prefix in expected.items():
        assert a[key].shape == (*prefix, 1024) and a[key].dtype == np.uint8
    for field in ('center16', 'center32'):
        assert a[field].shape == (512,) and a[field].dtype == np.float64 and np.isfinite(a[field]).all()
    assert a['text'].shape == (2, 42, 2, 24, 4, 16) and a['text'].dtype == np.uint16
    assert a['text'].max() < 10000
    for key in ('half', 'child'):
        original = a[key+'_source']
        assert original.shape == a[key].shape
        values(original)
        if name == 'Mean':
            equal(original, a[key])
    consistent(a['root'], a['half_source'])
    consistent(a['half_source'], a['child_source'])
    consistent(a['child_source'], a['text'])
    values(a['retyped'][1])
    with np.load(f303/(name+'.npz')) as ref:
        equal(a['query'].reshape(672, 1024), ref['wire'][:672])
        equal(a['center16'], ref['center'])
    with np.load(f303/(name+'-read.npz')) as f:
        return f['decoded'].reshape(42, 2, 4, 16)


def votes(a, rows, pos, stored):
    """Only one gallery at a time. Keep label positions out of the key comparisons."""
    query = normalized(a['query'], a['center16'])
    shape = (42, 2, 24, 4)
    address = {k:np.empty(shape, dtype='f8') for k in ROUTES}
    neutral = {k:np.empty(shape, dtype='f8') for k in ('Expanded', 'Greedy')}
    hop = np.empty(shape, dtype='f8')
    exact, marker = np.empty(shape, bool), np.empty(shape, bool)
    reference = stored[:, ::-1] == rows[0, :, ::-1]
    ref_exact = np.broadcast_to(reference.all(-1)[:, :, None, :], shape)
    ref_mark = np.take_along_axis(reference, pos[:, ::-1, :, None], axis=3)[..., 0]
    ref_mark = np.broadcast_to(ref_mark[:, :, None, :], shape)
    for e in range(42):
        for s in (0, 1):
            other = 1-s
            for variant in (0, 1):
                idx = (variant, e, s)
                q = query[idx]
                def similarities(field, center):
                    x = normalized(a[field][idx], a[center])
                    return q @ x.swapaxes(1, 2)
                children = similarities('child', 'center16')
                halves = similarities('half', 'center32')
                full, branch, within = choose(children, halves)
                if variant:
                    neutral['Expanded'][e, s] = full
                    neutral['Greedy'][e, s] = branch*within
                    continue
                original = query[0, e, other][np.asarray(ORDERS)]
                kept = q @ original.swapaxes(1, 2)
                retyped = similarities('retyped', 'center16')
                hop[e, s] = branch
                address['Expanded'][e, s] = full
                address['Greedy'][e, s] = branch*within
                address['Told'][e, s] = within
                address['RandomHalf'][e, s] = .5*within
                address['Uniform'][e, s] = .25
                for route, matrix in [('Retyped', retyped), ('Stored', kept)]:
                    address[route][e, s] = np.take_along_axis(weights(matrix), SLOT[..., None], 2)[:, :, 0]
                # Gather by the inverse permutation, then score in original family order.
                predicted = a['text'][idx][np.arange(24)[:, None], SLOT]
                ok = predicted == rows[0, e, other]
                exact[e, s] = ok.all(2)
                marker[e, s] = ok[:, np.arange(4), pos[e, other]]
    return address, neutral, hop, exact, marker, ref_exact, ref_mark


def recount(a, name, rows, pos, joined, f303, prior, stats):
    stored = check_wires(a, name, f303)
    values(a['root'])
    address, neutral, hop, exact, marker, ref_exact, ref_mark = votes(a, rows, pos, stored)
    result = dict(hop=interval(hop, stats['hop']))
    for route, x in address.items():
        rec = stats[route]
        assert np.isfinite(x).all() and np.all((x >= 0) & (x <= 1))
        ok, word = (ref_exact, ref_mark) if route == 'Stored' else (exact, marker)
        values_by_name = dict(address=x, joint=x*ok, marker=x*word, reading=ok, animal=word)
        result[route] = {k:interval(val, rec[k]) for k, val in values_by_name.items()}
        close(x.mean((0, 2, 3)), rec['directions'])
        close(x.mean((0, 1, 2)), rec['families'])
        close([x[:, :, SLOT == j].mean() for j in range(4)], rec['positions'])
        if route in neutral:
            result[route]['neutral'] = interval(neutral[route], stats['neutral'][route])
    for k in ('address', 'joint', 'marker'):
        close(result['Stored'][k], prior['returns'][name]['original'][k]['episodes'])
    # A regenerated child with the original words must have its ordinary 16-ID key.
    for i, order in enumerate(ORDERS):
        same = np.all(a['text'][:, :, :, i] == joined[:, :, :, i].reshape(2, 42, 2, 4, 16), axis=-1)
        if same.any():
            x = a['retyped'][:, :, :, i][same]
            y = a['query'][:, :, ::-1][:, :, :, list(order)][same]
            np.testing.assert_allclose(values(x), values(y), rtol=0, atol=1e-3)
    return result


def decision(arms, info):
    primary = arms['Both']
    checks = {}
    for route in ('Expanded', 'Greedy'):
        trial = primary[route]
        acc, joint = trial['address'], trial['joint']
        lower = lambda v: bounds(v)[0]
        paired = info['paired'][route]
        effects = dict(neutral=acc-trial['neutral'], mean=acc-arms['Mean'][route]['address'],
                       uniform=joint-primary['Uniform']['joint'])
        for other in ('Expanded', 'Stored', 'Told', 'RandomHalf', 'Retyped'):
            for key in ('address', 'joint'):
                effects[other+'_'+key] = trial[key]-primary[other][key]
        assert set(paired) == set(effects)
        for name, values in effects.items():
            close(paired[name]['estimate'], values.mean())
            close(paired[name]['episodes'], values)
            close(paired[name]['ci95'], bounds(values))
        passed = [acc.mean() >= .4, lower(acc) > .25,
                  min(info['arms']['Both'][route]['directions']) > .25,
                  lower(acc-trial['neutral']) > 0, lower(acc-arms['Mean'][route]['address']) > 0,
                  joint.mean() >= .3, lower(joint-primary['Uniform']['joint']) > 0]
        if route == 'Greedy':
            passed.extend([lower(primary['hop']) > .5, lower(acc-primary['Expanded']['address']) > -.05,
                           lower(joint-primary['Expanded']['joint']) > -.05])
        checks[route] = all(passed)
    assert checks == info['checks']
    assert info['decision'] == ('success' if checks['Expanded'] else 'negative')


def audit(out, f257, f263, f284, f289, f290, f303):
    result, prior = inputs(out, f257, f263, f284, f289, f290, f303)
    rows, pos, joined = panel(f257, f290)
    centers = load(out/'setup.json')['centers']
    scores = {}
    for name in MODELS:
        with np.load(out/(name+'.npz')) as f:
            data = dict(f)
        assert [sha256(data[k]).hexdigest() for k in ('center16', 'center32')] == centers[name]
        scores[name] = recount(data, name, rows, pos, joined, f303, prior, result['arms'][name])
        del data
    decision(scores, result)
    print('F307 independent CPU recount passed', result['decision'], result['checks'])


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 8
    audit(*map(Path, sys.argv[1:]))
