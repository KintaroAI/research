"""F307. Order-balanced routing. Labels enter only after making every choice."""
from itertools import permutations

import numpy as np

from keyrate_codec import values
from neighbor_probe import interval, vote

ORDER = np.asarray(list(permutations(range(4))))
SIDES = (42, 2)
ARMS = ('Both', 'Next', 'Mean')


def candidates(items):
    """Map [gallery, side, family, ...] to all opposite-side arrangements."""
    assert items.shape[:3] == (*SIDES, 4)
    return items[:, ::-1, ORDER]


def scores(query, candidates):
    # Broadcast the same four queries over all reader orders.
    return np.einsum('gsqd,gspkd->gspqk', query, candidates)


def keys(wire, center):
    x = values(wire.reshape(-1, 1024)) - center
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    assert np.isfinite(norm).all() and norm.min() > 0
    return (x / norm).reshape(*wire.shape[:-1], 512)


def route(halves, children):
    """Use only scores and physical adjacency. Never inspect the target order."""
    shape = halves.shape[:-1]
    assert children.shape == (*shape, 4) and halves.shape[-1] == 2
    top = vote(halves)
    inside = vote(children.reshape(*shape, 2, 2))
    expanded = vote(children)
    greedy = (inside * top[..., None]).reshape(*shape, 4)
    random = .5 * inside.reshape(*shape, 4)
    return expanded, greedy, random, top


def correct(weights):
    # Family j belongs at position ORDER[p].index(j) on order p.
    mask = np.eye(4)[ORDER].transpose(0, 2, 1)
    return (weights * mask).sum(-1)


def labeled(sim, halves):
    """Add the told-half diagnostic only after the deployable votes."""
    expanded, greedy, random, first = route(halves, sim)
    location = np.argsort(ORDER, axis=1) // 2
    truth = np.eye(2)[location]
    hop = (first * truth).sum(-1)
    label = truth.repeat(2, axis=-1)
    return dict(Expanded=expanded, Greedy=greedy, RandomHalf=random,
                Told=random * 2 * label, Uniform=np.full_like(sim, .25)), hop


def assess(weights, recovered, original, pos):
    """Evaluate on all queries. Restore family order for the chosen payload only."""
    assert weights.shape == (42, 2, 24, 4, 4)
    np.testing.assert_allclose(weights.sum(-1), 1, atol=1e-12)
    hits = correct(weights)
    indices = np.argsort(ORDER, axis=1)
    by_family = np.take_along_axis(recovered, indices[None, None, ..., None], axis=3)
    ok = by_family == original[:, ::-1, None, :, :]
    exact = ok.all(-1)
    marker = np.take_along_axis(ok, pos[:, ::-1, None, :, None], -1)[..., 0]
    by_position = np.take_along_axis(hits, ORDER[None, None], axis=3)
    return dict(address=interval(hits), reading=interval(exact), animal=interval(marker),
                marker=interval(hits * marker), joint=interval(hits * exact),
                directions=hits.mean((0, 2, 3)).tolist(), families=hits.mean((0, 1, 2)).tolist(),
                positions=by_position.mean((0, 1, 2)).tolist())


def evaluate(payload, data, separate, standalone):
    q, h, c = payload['query'], payload['half'], payload['child']
    a, b = payload['center16'], payload['center32']
    neutral = {}
    for j in (1, 0):
        query = keys(q[j], a)
        halves = scores(query, keys(h[j], b))
        children = scores(query, keys(c[j], a))
        policies, hop = labeled(children, halves)
        if j == 1:
            neutral = {k:interval(correct(policies[k])) for k in ('Expanded', 'Greedy')}
    policies['Retyped'] = vote(scores(query, keys(payload['retyped'][0], a)))
    policies['Stored'] = vote(scores(query, candidates(query)))
    result = dict(hop=interval(hop), neutral=neutral)
    original = data['ids'][0].reshape(42, 2, 4, 16)
    pos = data['pos'].reshape(42, 2, 4)
    for label, weights in policies.items():
        target = candidates(separate.reshape(42, 2, 4, 16)) if label == 'Stored' else payload['text'][0]
        result[label] = assess(weights, target, original, pos)
    for metric in ('address', 'joint', 'marker'):
        np.testing.assert_allclose(result['Stored'][metric]['episodes'], standalone[metric]['episodes'],
                                   atol=1e-12, rtol=0)
    return result


def compare(arms):
    focus = arms['Both']
    def gap(u, v):
        return interval(np.asarray(u['episodes'])-v['episodes'])
    comparisons, checks = {}, {}
    for approach in ('Expanded', 'Greedy'):
        p = focus[approach]
        d = comparisons[approach] = {
            'neutral':gap(p['address'], focus['neutral'][approach]),
            'uniform':gap(p['joint'], focus['Uniform']['joint']),
            'mean':gap(p['address'], arms['Mean'][approach]['address']),
        }
        for metric in ('address', 'joint'):
            for alt in ('Expanded', 'Stored', 'Told', 'RandomHalf', 'Retyped'):
                d[alt+'_'+metric] = gap(p[metric], focus[alt][metric])
        checks[approach] = (p['address']['estimate'] >= .40 and p['address']['ci95'][0] > .25
                            and min(p['directions']) > .25 and p['joint']['estimate'] >= .30
                            and all(d[k]['ci95'][0] > 0 for k in ('neutral', 'uniform', 'mean')))
    checks['Greedy'] &= (focus['hop']['ci95'][0] > .5 and
        all(comparisons['Greedy']['Expanded_'+m]['ci95'][0] > -.05 for m in ('address', 'joint')))
    return comparisons, checks
