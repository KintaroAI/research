"""F123. Compare autonomous, permanent and absent second learners."""
import json
from pathlib import Path
import sys

import numpy as np

from notice_style import N, OFFSETS, ARMS, ORDERS, MIXED, PROBE, LOG, read, save, schedule

LIVE = ('mix', 'story', 'play', 'return')


def intervals(offset, flags):
    s = np.flatnonzero(flags)+offset
    return dict(all=slice(None), before=slice(offset), mix=slice(offset,offset+MIXED),
                story=np.flatnonzero(~flags[:MIXED])+offset, play=s, first=s[:256], last=s[-256:],
                **{'return':slice(offset+MIXED,None)})


def serve(raw, slices, updates=None):
    """Marginalize predictions starting from equal weights whenever a pair is available."""
    a = raw[:,32:,0].sum(axis=1,dtype=float)
    present = raw[:,0,1]>=0 if raw.shape[2]>1 else np.zeros(len(raw),bool)
    b = raw[:,32:,1].sum(axis=1,dtype=float) if raw.shape[2]>1 else np.zeros_like(a)
    combined = a.copy()
    combined[present] = LOG-np.logaddexp(-a[present],-b[present])
    assert np.all(combined[present] <= np.minimum(a,b)[present]+LOG+1e-9)
    results = {}
    for name, idx in slices.items():
        seen = present[idx]
        results[name] = dict(n=len(seen), available=int(seen.sum()), pair=float(combined[idx].mean()/96/LOG),
                             first=float(a[idx].mean()/96/LOG),
                             second=float(b[idx][seen].mean()/96/LOG) if np.any(seen) else None,
                             writes=int(updates[idx].sum()) if updates is not None else None)
    return results


def assess(folder, name, flags):
    state = read(folder/'state.json')
    with np.load(folder/'trace.npz') as z:
        writes = z['updates']
        live = serve(z['online'], (intervals(OFFSETS[name],flags) if name != "Plain" else dict(all=slice(None))), writes)
        monitor = int((z['checks'][:,0]>=0).sum())*128
    held = {}
    for n in schedule(name):
        raw = np.load(folder/f'test_{n:05}.npy')
        held[str(n)] = serve(raw, dict(story=slice(PROBE),play=slice(PROBE,None)))
    active = live['all']['available']
    copies = len(state['copies'])
    cost = dict(first=N-int(writes.sum()), second=int(writes.sum()), snapshots=copies,
                monitor=monitor, targets=128*(N+active)+monitor,
                switches=int(np.count_nonzero(np.diff(writes))),
                served_bytes=562176*12*(1+int(state['trigger'] is not None)),
                workspace_bytes=562176*12*(1+int(bool(copies) or state['arm']=='Permanent')))
    return dict(online=live, probes=held, cost=cost, trigger=state['trigger'], alerts=state['alerts'])


def decide(arms, quiet, offset):
    out = {}
    for rule in ('Loss','Progress'):
        a, one, both = (arms[k] for k in (rule,'Single','Permanent'))
        start, middle, end = [a['probes'][str(n)] for n in (offset,offset+MIXED,N)]
        def close(b):
            return all(a['online'][k]['pair'] <= b['online'][k]['pair']+.03 for k in LIVE)
        t = a['trigger']
        gates = dict(timely=rule not in quiet and t is not None and offset<t<=offset+128,
                     acquire=middle['play']['pair']<=start['play']['pair']-.03,
                     retain=end['play']['pair']<=middle['play']['pair']+.03,
                     story=max(middle['story']['pair'],end['story']['pair'])<=start['story']['pair']+.03,
                     single=close(one) and end['play']['pair']<=one['probes'][str(N)]['play']['pair']-.03
                              and end['story']['pair']<=one['probes'][str(N)]['story']['pair']+.03,
                     permanent=close(both) and all(end[k]['pair']<=both['probes'][str(N)][k]['pair']+.03
                                                  for k in ('play','story')))
        gates['passed'] = all(gates.values())
        gates['saved'] = gates['passed'] and a['cost']['targets']<both['cost']['targets']
        out[rule] = gates
    return out


def main(root):
    with np.load(root/'data.npz') as z:
        flags = z['shakespeare']
    cases, plain, choices = {}, {}, {}
    for order in ORDERS:
        plain[order] = assess(root/order/'Plain'/'Monitor','Plain',np.zeros_like(flags))
        for name in ('Early','Late'):
            key = order+'/'+name
            folder = root/order/name
            arms = {k: assess(folder/k,name,flags) for k in ARMS}
            verdict = decide(arms,plain[order]['alerts'],OFFSETS[name])
            print(key, 'Plain', plain[order]['alerts'], verdict)
            cases[key] = dict(offset=OFFSETS[name], arms=arms, gates=verdict)
            choices[key] = {}
            for k in ARMS:
                with np.load(folder/k/'trace.npz') as z:
                    choices[key][k] = ''.join(map(str,z['updates']))
    result = dict(plain=plain,cases=cases)
    save(root/'summary.json', result)
    page = Path(__file__).with_suffix('.html.in').read_text()
    payload = dict(result=result, choices=choices, kinds=''.join(map(str,flags.astype(int))))
    (root/'comparison.html').write_text(page.replace('@DATA@',json.dumps(payload,allow_nan=False)))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
