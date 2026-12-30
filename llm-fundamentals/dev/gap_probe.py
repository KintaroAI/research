"""F348. Nested observed costs and paired within-story changes."""
import numpy as np

import resume_probe as base

NESTED = {'One':1, 'First32':32}
COMPARE = ('Trigram', 'Sign', 'Float', 'One', 'First32', 'Likelihood', 'Located', 'Recent')


def route(signals):
    price = signals['price']
    assert price.ndim == 3 and price.shape[1:] == (4, 96)
    return {k:base.ranking(-price[:, :, :n].sum(-1), signals['tie']) for k, n in NESTED.items()}


def wins(price, label):
    stats = {}
    for k, n in {**NESTED, 'Likelihood':96}.items():
        loss = price[:, :, :n].sum(-1)
        matched = loss[np.arange(len(loss)), label]
        other = loss[np.arange(4)[None, :] != label[:, None]].reshape(len(loss), 3)
        margin = other.min(1)-matched
        stats[k] = dict(wins=int((margin > 0).sum()), ties=int((margin == 0).sum()),
                        right=float(matched.mean()), wrong=float(other.mean()))
    return stats


def passed(pilot):
    assert set(pilot) == {'Adjacent', 'Gap32'}
    return all(p['gain'] >= .02 and p['over_suffix'] > 0 for p in pilot.values())


def scores(answers, choices, truth):
    """A positive paired difference means the gap lost accuracy or raised cost."""
    matrix = np.stack([answers[k]['cost'] for k in base.FIXED], axis=1).mean(-1)
    rows = np.arange(len(matrix))
    result = {}
    for k in COMPARE:
        use = truth if k == 'Located' else choices[k]
        result[k] = dict(correct=(use == truth).astype('f8'), cost=matrix[rows, use])
    return result


def changes(values, groups):
    earlier = values['Gap32']
    full = values['Adjacent']
    return {k:dict(lost=base.interval(full[k]['correct']-earlier[k]['correct'], groups),
                   extra=base.interval(earlier[k]['cost']-full[k]['cost'], groups))
            for k in COMPARE}
