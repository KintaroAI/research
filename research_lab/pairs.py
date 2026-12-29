"""Replay two cached readers. No corpus names, switch labels or future feedback."""

import numpy as np


def charges(routes, warmup):
    """A second reader must catch up through its last joint prediction."""
    last = np.where(routes == 2, np.arange(routes.shape[-1]) + warmup + 1, 0)
    return warmup + routes.shape[-1] + last.max(axis=-1)


def mix(nats, routes, restart=.5):
    """Score passages x time x readers with 0/1 solo and 2 joint.

    First invitations are equal. At each subsequent joint start, restart
    denotes the last solo reader's share. Solo observations are not used
    as evidence for the joint mixture. Routes must be supplied causally.
    """
    loss = np.asarray(nats, dtype=float)
    if routes.ndim != 2 or loss.shape != (*routes.shape, 2):
        raise ValueError("expected two losses per reader pair and target")
    if not (0 < restart < 1 and np.isin(routes, [0, 1, 2]).all()
            and np.isfinite(loss).all() and (loss >= 0).all()):
        raise ValueError("invalid probability, route or observed cost")

    joint = routes == 2
    t = np.arange(routes.shape[1])
    # Index of the first target since the last solo, or t+1 on a solo.
    start = np.maximum.accumulate(np.where(joint, 0, t+1), axis=1)
    rows = np.arange(len(loss))[:, None]
    prior_solo = routes[rows, np.maximum(start-1, 0)]
    earlier = np.pad(joint.cumsum(axis=1), ((0, 0), (1, 0)))
    reentry = earlier[rows, start] > 0
    p0 = np.where(reentry, np.where(prior_solo == 0, restart, 1-restart), .5)
    # Differences of cumulative log evidence telescope within a joint spell.
    # Cumulative cost at a solo is zero, including before a new invitation.
    prefix = np.pad(loss.cumsum(axis=1), ((0, 0), (1, 0), (0, 0)))
    total = prefix[:, 1:] - prefix[rows, start]
    cost = -np.logaddexp(np.log(p0)-total[..., 0], np.log1p(-p0)-total[..., 1])
    increments = np.diff(np.where(joint, cost, 0.), axis=1, prepend=0.)
    solo = np.where(routes == 0, loss[..., 0], loss[..., 1])
    return np.where(joint, increments, solo) / np.log(2.)
