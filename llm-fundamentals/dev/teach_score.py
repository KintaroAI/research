"""F121. Score only pre-update predictions, evaluating event types after practice."""
import json
from pathlib import Path
import sys

import numpy as np

from teach_residual import ORDERS, ARMS, CHECKS, STEPS, MIXED, LOG, save


def scores(values, pieces, choices=None):
    assert values.shape[1] == 128 and np.isfinite(values).all() and values.min() >= 0
    parts = values[:,32:].mean(axis=1, dtype=float)/LOG
    # Sum of causal log losses with posterior weights after each observed character.
    b = 96*LOG
    combined = (np.log(parts.shape[1])-np.logaddexp.reduce(-parts*b, axis=1))/b
    assert (combined <= parts.min(1)+np.log2(parts.shape[1])/96+1e-9).all()
    return {k: dict(n=len(combined[s]), second=int(choices[s].sum()) if choices is not None else None,
                    pair=float(combined[s].mean()), core=float(parts[s,0].mean()),
                    extra=float(parts[s,1].mean()) if parts.shape[1] > 1 else None)
            for k, s in pieces.items()}


def assess(folder, kinds):
    select = np.load(folder/'choices.npy')
    raw = np.load(folder/'online.npy')
    positions = np.flatnonzero(kinds)
    assert len(positions) == 2048 and positions[-1] < MIXED
    pieces = {'mix':slice(MIXED), 'ordinary':np.flatnonzero(~kinds[:MIXED]),
              'reversed':positions, 'return':slice(MIXED,None), 'first':slice(MIXED,MIXED+256),
              'last':slice(-256,None), 'early_reversed':positions[:256], 'late_reversed':positions[-256:]}
    probes = {}
    for n in CHECKS:
        observed = np.load(folder/f'test_{n:05}.npy')
        probes[str(n)] = scores(observed, dict(ordinary=slice(506), reversed=slice(506,None)))
    count = raw.shape[2]
    return dict(online=scores(raw, pieces, select), probes=probes,
                cost=dict(targets=STEPS*128*count, bytes=562176*12*count,
                          first=STEPS-int(select.sum()), second=int(select.sum())))


def gates(arms):
    u, w, l = (arms[k] for k in ('Hard', 'Winner', 'Lag'))
    def value(arm, group, n=STEPS):
        return arm['probes'][str(n)][group]['pair']

    def online(arm, group):
        return arm['online'][group]['pair']

    ordinary, rev = 'ordinary', 'reversed'
    table = dict(acquire=value(u,rev,MIXED) <= value(u,rev,0)-.03,
                 ordinary=max(value(u,ordinary,n) for n in (MIXED,STEPS)) <= value(u,ordinary,0)+.03,
                 retain=value(u,rev) <= value(u,rev,MIXED)+.03,
                 final=all(value(u,k) <= value(w,k)+.03 for k in (ordinary,rev)),
                 online=all(online(u,k) <= online(w,k)+.03 for k in (ordinary,rev,'mix','return')))
    table['passed'] = all(table.values())
    table['targeting'] = value(u,rev) <= value(l,rev)-.03 and value(u,ordinary) <= value(l,ordinary)+.03
    table['prefer'] = table['passed'] and (value(u,rev) <= value(w,rev)-.03
                                            or online(u,rev) <= online(w,rev)-.03)
    return table


def main(root):
    result = {}
    with np.load(root/'data.npz') as z:
        kinds = z['reverse']
    for order in ORDERS:
        arms = {arm: assess(root/order/arm, kinds) for arm in ARMS}
        result[order] = dict(arms=arms, gates=gates(arms))
        print(order, result[order]['gates'])
    save(root/'summary.json', result)
    page = Path(__file__).with_suffix('.html.in').read_text()
    choices = {o: {a: ''.join(map(str, np.load(root/o/a/'choices.npy'))) for a in ARMS} for o in ORDERS}
    payload = dict(result=result, choices=choices, kinds=''.join(map(str, kinds.astype(int))))
    (root/'comparison.html').write_text(page.replace('@DATA@', json.dumps(payload, allow_nan=False)))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
