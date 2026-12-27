"""First-return diagnostics for task 00083. No training or model inference."""
import math

import numpy as np

from third_branch import HAZARD, three

MARGIN = 0.03
TARGETS = 128


def gap_bound(weight, n=TARGETS):
    """Maximum excess bits per character over always predicting with this parent."""
    if not 0 < weight <= 1 or n < 1:
        raise ValueError("Expected positive prior and target count")
    return (-math.log2(weight) - (n - 1) * math.log2(1 - HAZARD)) / n


def two(bits, prior):
    """Carry the actual prior across returns. two_paths.filter_prior starts uniformly."""
    weights = np.empty_like(bits, dtype=np.float64)
    costs = np.empty(len(bits))
    p = np.array(prior, dtype=np.float64)
    for i, likelihood in enumerate(np.exp2(-bits)):
        weights[i] = p
        joint = p * likelihood
        total = joint.sum()
        costs[i] = -math.log2(total)
        p = HAZARD + (1 - 2 * HAZARD) * joint / total
    return costs, weights


def compare(bits, prior, parent):
    """Score the same targets with all learners and both ways to remove each sibling.

    Columns are original learner 0, original learner 1, copy. Each result contains
    (target losses, pre-target weights) with the removed column omitted for two-way runs.
    """
    bits = np.asarray(bits, dtype=np.float64)
    prior = np.asarray(prior, dtype=np.float64)
    if bits.ndim != 2 or bits.shape[1] != 3 or not bits.shape[0] or parent not in (0, 1):
        raise ValueError("Need three aligned learner columns and parent index 0 or 1")
    if not np.isfinite(bits).all() or (bits < 0).any():
        raise ValueError("Expected finite nonnegative losses in bits")
    if prior.shape != (3,) or not (prior > 0).all() or not abs(prior.sum() - 1) < 1e-12:
        raise ValueError("Expected three positive probabilities summing to one")
    runs = {"all": three(bits, prior)}
    for name, drop, keep in (("parent", parent, 2), ("copy", 2, parent)):
        merged = prior.copy()
        merged[keep] += prior[drop]
        runs["without_" + name] = two(np.delete(bits, drop, axis=1), np.delete(merged, drop))
        replaced = bits.copy()
        replaced[:, drop] = bits[:, keep]
        runs["replace_" + name] = three(replaced, prior)
    return runs


def first_return(bits, prior, parent):
    """Evaluator only. Keep the raw matched records as well as both interpretations."""
    if np.shape(bits) != (TARGETS, 3):
        raise ValueError("Need exactly the first 128 targets before any return update")
    runs = compare(bits, prior, parent)
    own = float(np.mean(np.asarray(bits, dtype=np.float64)[:, parent]))
    deployed = float(runs["all"][0].mean())
    gap = deployed - own
    if gap > gap_bound(prior[parent]) + 1e-12:
        raise ArithmeticError("Mixture exceeds the always-parent upper bound")
    checks = {}
    for route in ("without_parent", "replace_parent"):
        other = float(runs[route][0].mean())
        a, b = other - own, other - deployed
        checks[route] = dict(A=a, B=b, gap=gap, eligible=a > MARGIN,
                             flag=a > MARGIN and b <= MARGIN and gap > MARGIN)
    return checks, runs
