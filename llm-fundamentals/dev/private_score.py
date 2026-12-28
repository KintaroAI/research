"""F124. Evaluate held deployment, live predictions, training allocations and storage."""
import json
from pathlib import Path
import sys

import numpy as np

from private_style import W, CHECKS, MIXED, STEPS, ARMS, ORDERS, read, save
from natural_score import assess, LIVE, SOURCES

ALL = ('Full',*ARMS,'Single')


def verdict(arm, full, single):
    def probe(n,k,a=arm):
        return a['probes'][str(n)][k]['pair']
    def live(k,a=arm):
        return a['online'][k]['pair']

    gaps = {k+str(n):probe(n,k)-probe(n,k,full) for n in (MIXED,STEPS) for k in SOURCES}
    gaps.update({k:live(k)-live(k,full) for k in LIVE})
    tests = dict(acquire=probe(MIXED,'play')<=probe(0,'play')-.03,
                 retain=probe(STEPS,'play')<=probe(MIXED,'play')+.03,
                 story=max(probe(n,'story') for n in (MIXED,STEPS))<=probe(0,'story')+.03,
                 full=all(probe(n,k)<=probe(n,k,full)+.03 for n in (MIXED,STEPS) for k in SOURCES)
                 and all(live(k)<=live(k,full)+.03 for k in LIVE),
                 single=probe(STEPS,'play')<=probe(STEPS,'play',single)-.03
                 and probe(STEPS,'story')<=probe(STEPS,'story',single)+.03)
    return dict(passed=all(tests.values()), tests=tests, gaps=gaps, worst=max(gaps.values()))


def evaluate(base, root, order, flags):
    arms = {}
    source = read(base/'summary.json')[order]['arms']
    for arm in ALL:
        ref = arm in ('Full','Single')
        folder = base/order/('Winner' if arm=='Full' else arm) if ref else root/order/arm
        result = assess(folder,flags)
        if ref:
            assert result == source[folder.name]
        raw = np.load(folder/'online.npy')
        assignments = np.load(folder/'choices.npy')
        prefers = raw.sum(axis=1,dtype=float).argmin(axis=1)
        if ref:
            np.testing.assert_array_equal(prefers,assignments)
        cost = result['cost']
        if arm=='Full':
            cost.update(private=W,weights=2*W,moments=4*W)
        elif arm=='Single':
            cost.update(private=0,weights=W,moments=2*W)
        else:
            cost.update(read(folder/'state.json')['counts'])
        disagree = prefers!=assignments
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
