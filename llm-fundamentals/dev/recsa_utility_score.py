"""F524. Paired whole-story estimates with both source conditions kept together."""
import numpy as np
from recsa_utility_model import NAMES, issued

SEED = 5242
TRIALS = 5000


def evaluate(wins, costs):
    """Savings against Recent, in bits per predicted subword."""
    return {k: (costs[:, 0]-issued(prior, costs)) for k, prior in wins.items()}


def decision(gains):
    # Utility vs Soft on present trials, two balanced advantages, missing safety.
    if gains[0][0] < .001 or min(g[0] for g in gains[1:3]) <= 0 or gains[3][0] >= .005:
        return 'negative'
    if min(g[1] for g in gains[:3]) <= 0 or gains[3][2] >= .005:
        return 'inconclusive'
    return 'success'


def attribution(estimate):
    if estimate[0] <= 0:
        return 'negative'
    return 'success' if estimate[1] > 0 else 'inconclusive'


def resample(values, shard):
    rng = np.random.default_rng(SEED)
    parts = [np.flatnonzero(shard == i) for i in np.unique(shard)]
    assert len(set(map(len, parts))) == 1
    draws = np.zeros((TRIALS, len(values.T)))
    for indices in parts:
        for j in range(0, TRIALS, 100):
            sampled = rng.choice(indices, (100, len(indices)))
            draws[j:j+100] += values[sampled].mean(1)/len(parts)
    estimates = np.vstack((values.mean(0), np.quantile(draws, [.025, .975], axis=0)))
    return estimates.T.tolist()


def support(a):
    yes, no = [np.flatnonzero(a['present'] == v) for v in (True, False)]
    return [ix[np.argsort(a['ask'][ix])] for ix in (yes, no)]


def metrics(a, labels, priors, gain):
    target = labels[a['target']] == 0
    ids = support(a)
    shared = labels[a['query']]
    # Report rows without a capitalized ID in the available query. Lexicon
    # membership never enters the model or it would qualify as a name signal.
    plain = (shared == 0).all(1)
    assert np.count_nonzero(plain) > 0
    size = a['records'].shape[2]
    yes, no = ids
    n = len(yes)
    utility = gain['Utility'].mean(1)
    result = dict(stories=n, covered=int((a['truth'] > 0).sum()),
                  located=float((a['suffix']-a['located']).mean()),
                  suffix=float(a['suffix'].mean()), other_ids=int(target[yes].sum()),
                  plain=int(plain[yes].sum()), policies={})
    contrasts = {'present': utility[yes]-gain['Soft'][yes].mean(1),
                 'missing': -utility[no], 'vs_recent': (utility[yes]+utility[no])/2}
    for key in NAMES:
        w = priors[key]
        z = gain[key]
        # Charge the full run of the scorer for Exchange and One. Recent
        # bypasses both finalist prices and both additional reads.
        positions = 127 if key == 'Recent' else 920+127+(127+size)*(1 if key in ('Soft','One') else 2)
        row = result['policies'][key] = dict(positions=positions)
        if key in ('Utility', 'Identity', 'Soft', 'One', 'Exchange'):
            best = np.argmax(w[:, 1:], axis=1)+1
            row.update(preferred=int((best == a['truth']).sum()),
                       correct_first=int(((w.argmax(1) == a['truth']) & (a['truth'] > 0)).sum()))
        for name, ix in zip(('present', 'missing'), ids):
            y = z[ix]
            row[name] = dict(saved=float(y.mean()), first=float(y[:, 0].mean()),
                             other=float(y[target[ix]].mean()), plain=float(y[plain[ix]].mean()),
                             harmed=int((y.sum(1) < -1.e-12).sum()),
                             worst=float(-y.sum(1).min()), old=float(1-w[ix, 0].mean()))
        if key not in ('Utility', 'Recent'):
            difference = utility-z.mean(1)
            contrasts[key] = (difference[yes]+difference[no])/2
    ci = result['effects'] = dict(zip(contrasts,
        resample(np.column_stack(list(contrasts.values())), a['shard'][yes]), strict=True))
    result['decision'] = decision([ci[k] for k in ('present','Soft','Equal','missing')])
    result['objective'] = attribution(ci['Identity'])
    return result
