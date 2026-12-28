"""F127. Compare detection, learning and retention at equal source totals."""
from pathlib import Path
import json
import sys

import numpy as np

from gradual_style import ARMS, ORDERS, MIXED, N, OFFSET, STOP, TIMES, read, save, prev
from notice_score import serve, intervals, LIVE


def periods(labels):
    groups = intervals(OFFSET, labels)
    for i in range(8):
        start = i*1024
        mask = labels[start:start+1024]
        for field, selected in [('play', mask), ('story', ~mask)]:
            groups[field+str(i)] = OFFSET+start+np.flatnonzero(selected)
    return groups


def measure(folder, labels):
    state = read(folder/'state.json')
    plain = labels is None
    with np.load(folder/'trace.npz') as z:
        raw, writes = z['online'], z['updates']
    live = serve(raw, {'all': slice(None)} if plain else periods(labels), writes)
    held = {}
    total = 0
    for n in TIMES:
        probe = np.load(folder/f'test_{n:05}.npy')
        total += probe.size
        held[str(n)] = serve(probe, dict(story=slice(506), play=slice(506, None)))
    active = live['all']['available']
    snapshots = len(state['copies'])
    split = state['trigger'] is not None
    cost = dict(first=N-int(writes.sum()), second=int(writes.sum()), checks=state['checks'], snapshots=snapshots,
                monitor=0, targets=(N+active)*128, switches=int(np.count_nonzero(np.diff(writes))),
                served_bytes=562176*12*(1+int(split)), workspace_bytes=562176*12*(1+int(split or snapshots>0)))
    results = dict(online=live, probes=held, cost=cost, trigger=state['trigger'], alerts=state['alerts'],
                   test_targets=total)
    return results, ''.join(map(str, writes)), prev.bpc(raw[:, :, 0])


def signals(values):
    """Uninterrupted Single path. One measurement after every passage within the mix."""
    span = values[OFFSET-287:STOP]
    windows = np.lib.stride_tricks.sliding_window_view(span, 288)
    base = windows[:, :256]
    mean = base.mean(axis=1)
    threshold = mean+5*base.std(axis=1, ddof=1)*np.sqrt(1/32+1/256)
    return np.column_stack((windows[:, -32:].mean(axis=1), threshold, mean))


def exposure(trace, labels, t):
    first = int(np.flatnonzero(labels)[0])+1
    peak = int(np.argmax(trace[:128, 0]-trace[:128, 1]))
    decision = None if t is None else t-OFFSET
    saved = None if t is None else 64*((t-1)//64)
    return dict(first=first, early=int(labels[:128].sum()), peak_at=peak+1,
                peak=float(trace[peak, 0]-trace[peak, 1]), delay=decision, backup=saved,
                seen=None if t is None else int(labels[:max(decision, 0)].sum()),
                saved_seen=None if t is None else int(labels[:max(saved-OFFSET, 0)].sum()))


def decision(scores, first, plain):
    rolling = scores['Rolling']
    t = rolling['trigger']
    pre, mix, end = [rolling['probes'][str(i)] for i in (OFFSET, STOP, N)]

    def match(key):
        other = scores[key]
        final = other['probes'][str(N)]
        return (end['play']['pair'] <= final['play']['pair']+(-.03 if key == 'Single' else .03)
                and end['story']['pair'] <= final['story']['pair']+.03 and
                all(rolling['online'][k]['pair'] <= other['online'][k]['pair']+.03 for k in LIVE))

    tests = dict(acquire=mix['play']['pair'] <= pre['play']['pair']-.03,
                 retain=end['play']['pair'] <= mix['play']['pair']+.03,
                 story=max(mix['story']['pair'], end['story']['pair']) <= pre['story']['pair']+.03,
                 permanent=match('Permanent'), single=match('Single'))
    quality = all(tests.values())
    timely = plain is None and t is not None and OFFSET+first <= t <= OFFSET+128
    passed = quality and timely
    return dict(**tests, quality=quality, timely=timely, passed=passed,
                saved=passed and rolling['cost']['targets'] < scores['Permanent']['cost']['targets'])


def main(prior, root):
    results, curves, choices, flags = {}, {}, {}, {}
    reference = read(prior/'summary.json')
    for name, folder, field in [('Gradual', root, 'labels'), ('Fresh', prior, 'fresh_labels')]:
        with np.load(folder/'data.npz') as z:
            labels = z[field]
        flags[name] = ''.join(map(str, labels[:MIXED].astype(int)))
        for order in ORDERS:
            key = order+'/'+name
            control, _, _ = measure(folder/order/'Control'/'Monitor', None)
            quiet = control['alerts'].get('Rolling')
            scores, choices[key] = {}, {}
            for arm in ARMS:
                value, updates, history = measure(folder/order/name/arm, labels)
                if name == 'Fresh':
                    original = reference['cases'][key]['arms'][arm]
                    assert all(value[k] == original[k] for k in original if k != 'online')
                    assert all(value['online'][k] == v for k, v in original['online'].items())
                scores[arm] = value
                choices[key][arm] = updates
                if arm == 'Single':
                    plot = signals(history)
            info = exposure(plot, labels, scores['Rolling']['trigger'])
            gates = decision(scores, info['first'], quiet)
            print(key, 'plain', quiet, 'exposure', info, 'criteria', gates, flush=True)
            curves[key] = plot.round(8).tolist()
            results[key] = dict(control=control, arms=scores, exposure=info, gates=gates)
    save(root/'summary.json', results)
    payload = dict(results=results, choices=choices, curves=curves, flags=flags)
    template = Path(__file__).with_suffix('.html.in').read_text()
    (root/'comparison.html').write_text(template.replace('@DATA@', json.dumps(payload, allow_nan=False)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
