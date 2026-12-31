"""F527. Keep both source conditions and each exchanged pair together."""
import numpy as np
from recsa_utility_model import issued
from recsa_assignment_rules import ARMS


def verdict(gains, cost):
    if any(row[0] <= 0 for row in gains) or cost[0] >= .005:
        return 'negative'
    if any(row[1] <= 0 for row in gains) or cost[2] >= .005:
        return 'inconclusive'
    return 'success'


def intervals(effects, pairs):
    """Pair means are exchangeable within bank and shard. All strata have equal size."""
    x = np.column_stack(list(effects.values()))
    joined = x[pairs].mean(2)
    rng = np.random.default_rng(5272)
    draws = np.zeros((5000, x.shape[1]))
    for stratum in joined:
        for j in range(0, len(draws), 100):
            picks = rng.integers(len(stratum), size=(100, len(stratum)))
            draws[j:j+100] += stratum[picks].mean(1)/len(joined)
    rows = np.vstack((x.mean(0), np.quantile(draws, [.025, .975], axis=0)))
    return dict(zip(effects, rows.T.tolist(), strict=True))


def measure(a, w, costs, ix, pairs, budget):
    gains, table, effects = {}, {}, {}
    for k in ARMS:
        row = table[k] = {}
        z = costs[:, 0]-issued(w[k], costs)
        assert z.sum(1).min() > -2.-1.e-10 and np.isfinite(z).all()
        gains[k] = z.mean(1)[ix]
        row['preferred'] = int(((w[k][:, 1:].argmax(1)+1) == a['truth']).sum())
        row['balanced'] = float(z.mean())
        for side, indices in zip(['present', 'missing'], ix, strict=True):
            v = z[indices]
            row[side] = dict(saved=float(v.mean()), first=float(v[:, 0].mean()),
                             harmed=int((v.sum(1) < -1.e-12).sum()),
                             trust=float(w[k][indices, 1:].sum(1).mean()))
    u, linear = gains['Utility'], gains['Linear']
    for k in ARMS[1:]:
        effects[k] = (u-gains[k]).mean(0)
    effects['utility_cost'] = -u[1]
    effects['linear_cost'] = -linear[1]
    effects['retention_balanced'] = (linear-.95*u).mean(0)
    effects['retention_present'] = linear[0]-.95*u[0]
    ci = intervals(effects, pairs)
    length = a['records'].shape[-1]
    positions = 920+127+(127+length)*(1 if budget == 'Two' else 2)
    return dict(arms=table, effects=ci, positions=positions,
                decision=verdict([ci['Fixed'], ci['Reassign']], ci['utility_cost']),
                linear=verdict([ci['retention_balanced'], ci['retention_present']], ci['linear_cost']))
