"""F126. Evaluate held deployment, live predictions, training allocations and storage."""
import json
from pathlib import Path
import sys

import numpy as np

from choose_style import W, ORDERS, ARMS, read, save
from private_score import verdict, MIXED
from natural_score import assess

ALL = ('Full',*ARMS,'Single')


def evaluate(base, root, order, flags):
    arms = {}
    source = read(base/'summary.json')[order]['arms']
    reference = np.load(base/order/'Winner'/'choices.npy')
    for arm in ALL:
        ref = arm in ('Full','Single')
        folder = base/order/('Winner' if arm=='Full' else arm) if ref else root/order/arm
        result = assess(folder,flags)
        if ref:
            assert result == source[folder.name]
        raw = np.load(folder/'online.npy')
        assignments = np.load(folder/'choices.npy')
        prefers = raw.sum(axis=1,dtype=float).argmin(axis=1)
        np.testing.assert_array_equal(prefers,assignments)
        cost = result['cost']
        if arm=='Full':
            cost.update(private=W,weights=2*W,moments=4*W)
        elif arm=='Single':
            cost.update(private=0,weights=W,moments=2*W)
        else:
            cost.update(read(folder/'state.json')['counts'])
        disagree = (reference!=assignments if arm!='Single' else np.zeros_like(reference,dtype=bool))
        if not ref:
            print(order,arm,'second copy writes by story, play, return',
                  *(int(assignments[idx].sum()) for idx in
                    (np.flatnonzero(~flags[:MIXED]),np.flatnonzero(flags),slice(MIXED,None))))
        result['disagreements'] = dict(all=int(disagree.sum()), play=int(disagree[flags].sum()),
                                        story=int(disagree[:MIXED][~flags[:MIXED]].sum()),
                                        **{'return':int(disagree[MIXED:].sum())})
        arms[arm] = result
    return dict(arms=arms,gates={k:verdict(arms[k],arms['Full'],arms['Single']) for k in ARMS})


def main(base, root):
    with np.load(base/'data.npz') as z:
        flags = z['shakespeare']
    data = {o:evaluate(base,root,o,flags) for o in ORDERS}
    sizes = {k:data[ORDERS[0]]['arms'][k]['cost']['weights'] for k in ARMS}
    worst = {k:max(r['gates'][k]['worst'] for r in data.values()) for k in ARMS}
    qualified = [k for k in ARMS if all(r['gates'][k]['passed'] for r in data.values())]
    result = dict(orders=data, worst=worst, smallest=min(qualified, key=sizes.get, default=None),
                  closest=min(worst,key=worst.get))
    print('Worst costs',worst,'passed both',qualified)
    save(root/'summary.json',result)
    page = Path(__file__).with_suffix('.html.in').read_text()
    (root/'comparison.html').write_text(page.replace('@DATA@',json.dumps(result,allow_nan=False)))


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
