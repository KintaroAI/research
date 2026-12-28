"""F122. Report the forecasts before learning and held performance by source."""
from pathlib import Path
import json
import sys

import numpy as np

from natural_practice import ARMS, ORDERS, STEPS, CHECKS, TEST, save
from teach_score import scores, MIXED

SOURCES = ('story', 'play')
LIVE = (*SOURCES, 'mix', 'return')


def assess(folder, flags):
    updates = np.load(folder/'choices.npy')
    raw = np.load(folder/'online.npy')
    positions = np.flatnonzero(flags)
    assert len(positions) == 2048 and positions[-1] < MIXED
    live = {'mix':slice(MIXED), 'story':np.flatnonzero(~flags[:MIXED]), 'play':positions,
            'return':slice(MIXED,None), 'first':slice(MIXED,MIXED+256), 'last':slice(-256,None),
            'early_play':positions[:256], 'late_play':positions[-256:]}
    probes = {}
    for n in CHECKS:
        observed = np.load(folder/f'test_{n:05}.npy')
        probes[str(n)] = scores(observed, dict(story=slice(TEST), play=slice(TEST,None)))
    count = raw.shape[2]
    return dict(online=scores(raw, live, updates), probes=probes,
                cost=dict(targets=STEPS*128*count, bytes=562176*12*count,
                          first=STEPS-int(updates.sum()), second=int(updates.sum())))


def gates(arms):
    def held(key, group, n=STEPS):
        return arms[key]['probes'][str(n)][group]['pair']

    def live(key, group):
        return arms[key]['online'][group]['pair']

    results = {}
    for key in ('Hard', 'Winner'):
        def close(reference):
            return (all(held(key,g) <= held(reference,g)+.03 for g in SOURCES)
                    and all(live(key,g) <= live(reference,g)+.03 for g in LIVE))

        def lead(reference):
            return (held(key,'play') <= held(reference,'play')-.03
                    and held(key,'story') <= held(reference,'story')+.03)

        acquire = held(key,'play',MIXED) <= held(key,'play',0)-.03
        story = max(held(key,'story',n) for n in (MIXED,STEPS)) <= held(key,'story',0)+.03
        retain = held(key,'play') <= held(key,'play',MIXED)+.03
        preserved = acquire and story and retain
        other = 'Hard' if key == 'Winner' else 'Winner'
        prefer = (held(key,'play') <= held(other,'play')-.03
                  or live(key,'play') <= live(other,'play')-.03)
        results[key] = dict(acquire=acquire, story=story, retain=retain,
                            split=preserved and lead('Single') and close('Single'),
                            targeting=preserved and lead('Lag'), source=close('Source'),
                            prefer=preserved and close(other) and prefer)
    return results


def main(root):
    with np.load(root/'data.npz') as z:
        flags = z['shakespeare']
    result = {}
    for order in ORDERS:
        arms = {arm: assess(root/order/arm, flags) for arm in ARMS}
        result[order] = dict(arms=arms, gates=gates(arms))
        print(order, result[order]['gates'])
    save(root/'summary.json', result)
    page = Path(__file__).with_suffix('.html.in').read_text()
    choices = {o: {a: ''.join(map(str, np.load(root/o/a/'choices.npy'))) for a in ARMS} for o in ORDERS}
    payload = dict(result=result, choices=choices, kinds=''.join(map(str, flags.astype(int))))
    (root/'comparison.html').write_text(page.replace('@DATA@', json.dumps(payload, allow_nan=False)))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
