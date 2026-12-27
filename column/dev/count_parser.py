"""C43. Marginalize spelling evidence for every feasible number of pieces."""
from collections import Counter
from math import comb, lcm
from random import Random

from piece_parser import PIECES, SCALE, best_path, lattice, statistics

DRAW = lcm(*range(1, 57))
UNIFORM = dict.fromkeys(PIECES, SCALE)


def alternatives(raw):
    """Each graph is one feasible piece count, in increasing order."""
    n = len(raw)
    if n < 2:
        raise ValueError('No split into pieces of two or three moves')
    return [lattice(raw, k) for k in range((n+2)//3, n//2+1)]


def marginal(graphs, weights):
    """Scale count likelihoods to a common integer denominator.

    In a k-piece split of n moves, there are n-2k triples and 3k-n
    pairs. The probability denominators are constant within each graph.
    The mean over length patterns removes the combinatorial factor.
    """
    totals = Counter()
    for key, weight in weights.items():
        totals[len(PIECES[key])] += weight
    denominators, sums = [], []
    for graph in graphs:
        k = len(graph)
        ends = {end for choices in graph[-1].values() for end, _ in choices}
        n, = ends
        triples = n-2*k
        denominators.append(comb(k, triples) * totals[2]**(k-triples) * totals[3]**triples)
        sums.append(statistics(graph, weights))
    common = lcm(*denominators)
    masses, uses = [], Counter()
    for d, (mass, contributions) in zip(denominators, sums, strict=True):
        factor = common//d
        masses.append(mass*factor)
        for key, value in contributions.items():
            uses[key] += factor*value
    assert sum(uses.values()) == sum(len(g)*m for g, m in zip(graphs, masses, strict=True))
    return masses, uses


def choose(graphs, weights, use_counts, draws):
    """Decide using pre-update scores. Blind keeps the same shadow update."""
    masses, uses = marginal(graphs, weights)
    scores = masses if use_counts else [1]*len(graphs)
    top = max(scores)
    best = [i for i, score in enumerate(scores) if score == top]
    count_draw, path_draw = draws
    assert DRAW % len(best) == 0
    index = best[count_draw % len(best)]
    active = weights if use_counts else UNIFORM
    # Run Viterbi for every k in both arms, including the unused alternatives.
    candidates = [best_path(g, active, path_draw, DRAW) for g in graphs]
    chosen, ties = candidates[index]
    mass = sum(masses)
    updated = {k: w + (2*SCALE*uses[k]+mass)//(2*mass) for k, w in weights.items()}
    # Only the exported diagnostic is rounded to floating point.
    return chosen, ties, len(best), [s/sum(scores) for s in scores], updated


def segment(stream, seed, use_counts, checkpoints):
    """Input is a stream of raw moves with trial edges. No labels or slot hint."""
    rng = Random(4300 + seed)
    weights = UNIFORM.copy()
    paths, ties, count_ties, posterior, snapshots = [], [], [], [], {}
    edges = 0
    for trial, raw in enumerate(stream, 1):
        graphs = alternatives(raw)
        edges += sum(len(choices) for graph in graphs for layer in graph for choices in layer.values())
        draws = rng.randrange(DRAW), rng.randrange(DRAW)
        path, ways, counts, probs, weights = choose(graphs, weights, use_counts, draws)
        assert ''.join(PIECES[k] for k in path) == raw
        paths.append(path)
        ties.append(ways)
        count_ties.append(counts)
        posterior.append(probs)
        if trial in checkpoints:
            snapshots[str(trial)] = weights
    return paths, dict(ties=ties, count_ties=count_ties, posterior=posterior,
                       weights=snapshots, edges=edges)
