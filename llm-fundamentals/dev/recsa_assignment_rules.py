"""F527. Fit fixed mixtures, exchange weights within strata and fit a small linear rule."""
import numpy as np
import torch
from torch import nn
import recsa_utility_model as utility

BUDGETS = ('Three', 'Two')
ARMS = ('Utility', 'Fixed', 'Reassign', 'Mass', 'Price', 'Linear')
eq = np.testing.assert_array_equal


def ordered(values, rank):
    """Move the preferred older view to or from column one. Recent stays in column zero."""
    assert len(values) == len(rank) and np.isin(rank, [0, 1]).all()
    order = np.stack((np.zeros_like(rank), rank+1, 2-rank), 1)
    return values[np.arange(len(rank))[:, None], order]


def likelihood(costs):
    total = costs.sum(2)
    return np.exp2(total.min(1)[:, None]-total)


def optimum(p, budget):
    """Solve the concave mixture fit by bisection on total trust and runner-up mass."""
    assert budget in BUDGETS and p.shape[1] == 3 and (p > 0).all() and np.isfinite(p).all()
    recent, winner, other = p.T
    slope = other-winner

    def split(total):
        base = recent*(1-total)+winner*total
        if budget == 'Two' or (slope/base).mean() <= 0:
            return 0., winner-recent
        high = .5*total
        if (slope/((1-total)*recent+high*(winner+other))).mean() >= 0:
            return high, .5*(winner+other)-recent
        low = 0.
        for _ in range(52):
            mid = (low+high)*.5
            if (slope/(base+mid*slope)).mean() > 0:
                low = mid
            else:
                high = mid
        return .5*(low+high), winner-recent

    def at(total):
        runner, direction = split(total)
        w = np.array([1-total, total-runner, runner])
        return w, (direction/(p@w)).mean()

    lo, hi = 0., .75
    initial = ((winner-recent)/recent).mean()
    if budget == 'Three':
        initial = max(initial, ((.5*(winner+other)-recent)/recent).mean())
    if initial <= 0:
        w = np.array([1., 0., 0.])
    elif at(hi)[1] >= 0:
        w = at(hi)[0]
    else:
        for _ in range(52):
            mid = (lo+hi)*.5
            if at(mid)[1] > 0:
                lo = mid
            else:
                hi = mid
        w = at(.5*(lo+hi))[0]
    vertices = np.array([[1., 0., 0.], [.25, .75, 0.], [.25, .375, .375]])
    gradient = (p/(p@w)[:, None]).mean(0)
    certificate = (vertices[:2 if budget == 'Two' else 3]-w) @ gradient
    assert w[0] >= .25 and w[1] >= w[2] >= 0 and certificate.max() < 1.e-8
    return w, certificate


def fixed(prior, rank, cost):
    routes = dict(Fixed=prior[:, 1:].argmax(1), Price=rank)
    return {budget: {name: optimum(ordered(likelihood(cost), order), budget)
                     for name, order in routes.items()} for budget in BUDGETS}


def pair_rows(ask, present, shard):
    """Map each story to both rows, then pair stories within origin bank and shard."""
    n = len(ask)//2
    ix = np.lexsort((ask, ~present)).reshape(2, n)
    eq(ask[ix], np.tile(np.arange(n), (2, 1)))
    eq(shard[ix[0]], shard[ix[1]])
    assert present[ix[0]].all() and not present[ix[1]].any()
    group = 2*(ix[0]//n)+shard[ix[0]]
    rng = np.random.default_rng(5271)
    pairs = np.stack([rng.permutation(np.flatnonzero(group == g)).reshape(-1, 2)
                      for g in np.unique(group)])
    eq(np.sort(pairs.ravel()), np.arange(n))
    eq(group[pairs[:, :, 0]], group[pairs[:, :, 1]])
    donor = np.empty(2*n, dtype='i8')
    donor[ix[:, pairs]] = ix[:, pairs[:, :, ::-1]]
    eq(donor[donor], np.arange(len(ask)))
    eq(present[donor], present)
    eq(shard[donor], shard)
    eq(donor//n, np.arange(2*n)//n)
    assert (ask[donor] != ask).all()
    return ix, pairs, donor


def collapse(p):
    weights = np.zeros_like(p)
    weights[:, 0] = p[:, 0]
    weights[np.arange(len(p)), 1+p[:, 1:].argmax(1)] = p[:, 1:].sum(1)
    return weights


def assign(utility_prior, linear_prior, price, donor, constants, budget):
    rank = utility_prior[:, 1:].argmax(1)
    w = utility_prior if budget == 'Three' else collapse(utility_prior)
    sorted_w = ordered(w, rank)
    borrowed = ordered(sorted_w[donor], rank)
    old = w[:, 1:].sum(1)
    assert (old > 0).all()
    same = np.column_stack((w[donor, 0], w[:, 1:]*(old[donor]/old)[:, None]))
    if budget == 'Two':
        np.testing.assert_allclose(borrowed, same, atol=1.e-13, rtol=0)
        same = borrowed.copy()
    result = dict(Utility=w, Reassign=borrowed, Mass=same,
                  Linear=linear_prior if budget == 'Three' else collapse(linear_prior))
    for key, order in [('Fixed', rank), ('Price', price)]:
        result[key] = ordered(np.broadcast_to(constants[budget][key][0], w.shape), order)
    return result


class Linear(nn.Module):
    """One affine function shared between candidates. Same protection as F524."""
    def __init__(self):
        super().__init__()
        self.map = nn.Linear(42, 1)

    def forward(self, x):
        logits = self.map(x.flatten(2)).squeeze(-1)
        prior = torch.cat((torch.zeros_like(logits[:, :1]), logits), dim=1).softmax(1)
        return .75*prior+prior.new_tensor([.25, 0., 0.])


def train(x, cost, order, pilot=False):
    torch.manual_seed(utility.SEED)
    model = Linear().double()
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    y = torch.as_tensor(cost)
    log = []
    for i, row in enumerate(order[:1] if pilot else order):
        log.append(utility.step('Utility', model, opt, x[row], y[row], i))
    return model.eval().requires_grad_(False), np.asarray(log)
