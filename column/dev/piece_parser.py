"""Online unigram segmentation over six pieces, with no access to cues or outcomes."""
from collections import Counter
from itertools import product
from math import lcm
from random import Random

SLOTS = 6
SCALE = 1 << 16
DRAW = lcm(*range(1, 21))  # At most C(6,3) equal maxima.
PIECES = dict(zip('DEFGHIJKLMNO', (''.join(p) for n in (2, 3)
                                     for p in product('AB', repeat=n)), strict=True))
CODES = {word: k for k, word in PIECES.items()}


def lattice(raw, slots=SLOTS):
    """A vertex is (pieces used, primitive offset). Exclude all dead ends."""
    n = len(raw)
    if slots < 1 or not 2*slots <= n <= 3*slots or not set(raw) <= {'A', 'B'}:
        raise ValueError('Expected two or three A/B moves per slot')
    layers = []
    for t in range(slots):
        after = slots - t - 1
        layer = {}
        for start in range(2*t, 3*t+1):
            choices = [(j, CODES[raw[start:j]]) for j in (start+2, start+3)
                       if 2*after <= n-j <= 3*after]
            if choices:
                layer[start] = choices
        layers.append(layer)
    return layers


def best_path(layers, weights, draw, draw_range=DRAW):
    """Viterbi plus counts of tied suffixes. Unrank in lexical length order."""
    suffix = {j: (1, 1) for choices in layers[-1].values() for j, _ in choices}
    routes = []
    for layer in reversed(layers):
        values, links = {}, {}
        for i, choices in layer.items():
            scores = [(weights[k]*suffix[j][0], j, k, suffix[j][1]) for j, k in choices]
            best = max(score for score, *_ in scores)
            links[i] = [(j, k, ways) for score, j, k, ways in scores if score == best]
            values[i] = best, sum(ways for _, _, ways in links[i])
        routes.append(links)
        suffix = values
    ties = suffix[0][1]
    assert draw_range % ties == 0
    rank = draw % ties
    path, i = [], 0
    for links in reversed(routes):
        for j, k, ways in links[i]:
            if rank < ways:
                path.append(k)
                i = j
                break
            rank -= ways
    assert len(path) == len(layers) and rank == 0
    return ''.join(path), ties


def statistics(layers, weights):
    """Return total path mass and unnormalized expected occurrences."""
    forward = [{0: 1}]
    for layer in layers:
        totals = Counter()
        for i, choices in layer.items():
            for j, k in choices:
                totals[j] += forward[-1][i]*weights[k]
        forward.append(totals)
    assert len(forward[-1]) == 1
    mass = sum(forward[-1].values())
    backward = dict.fromkeys(forward[-1], 1)
    occurrences = Counter()
    for t in reversed(range(len(layers))):
        totals = Counter()
        for i, choices in layers[t].items():
            for j, k in choices:
                suffix = weights[k]*backward[j]
                totals[i] += suffix
                occurrences[k] += forward[t][i]*suffix
        backward = totals
    assert backward[0] == mass and sum(occurrences.values()) == len(layers)*mass
    return mass, occurrences


def update(layers, weights):
    """Expected piece counts under the previous model, summed before rounding."""
    mass, occurrences = statistics(layers, weights)
    return {k: w + (2*SCALE*occurrences[k]+mass)//(2*mass) for k,w in weights.items()}


def segment(stream, seed, use_counts, checkpoints):
    """One pass. Uniform performs the same update but ignores it when choosing."""
    rng = Random(4200 + seed)
    uniform = dict.fromkeys(PIECES, SCALE)
    weights = uniform.copy()
    paths, ties, snapshots = [], [], {}
    edges = 0
    for n, raw in enumerate(stream, 1):
        layers = lattice(raw)
        edges += sum(len(options) for layer in layers for options in layer.values())
        path, ways = best_path(layers, weights if use_counts else uniform, rng.randrange(DRAW))
        assert ''.join(PIECES[c] for c in path) == raw
        paths.append(path)
        ties.append(ways)
        weights = update(layers, weights)
        if n in checkpoints:
            snapshots[str(n)] = weights
    return paths, dict(ties=ties, weights=snapshots, edges=edges)
