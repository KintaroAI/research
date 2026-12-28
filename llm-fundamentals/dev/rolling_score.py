"""F125. Retain all F123 baselines, add rolling observations and another order."""
from pathlib import Path
import json
import sys

import numpy as np

from notice_score import intervals, serve, LIVE
from rolling_loss import (OFFSETS, ARMS, ORDERS, N, MIXED, CLOCK, schedule, read, save,
                          prev, scan, due)


def evaluate(folder, name, flags):
    meta = read(folder/'state.json')
    with np.load(folder/'trace.npz') as z:
        writes = z['updates']
        live = serve(z['online'], intervals(OFFSETS[name],flags),writes)
    probes = {str(n):serve(np.load(folder/f'test_{n:05}.npy'),
                          dict(story=slice(prev.PROBE),play=slice(prev.PROBE,None)))
              for n in schedule(name)}
    active = live['all']['available']
    counts = len(meta['copies'])
    cost = dict(first=N-int(writes.sum()),second=int(writes.sum()),snapshots=counts,
                monitor=0, targets=128*(N+active), checks=meta['checks'],
                switches=int(np.count_nonzero(np.diff(writes))),
                served_bytes=562176*12*(1+int(meta['trigger'] is not None)),
                workspace_bytes=562176*12*(1+int(bool(counts) or meta['arm']=='Permanent')))
    return dict(online=live,probes=probes,cost=cost,trigger=meta['trigger'],alerts=meta['alerts'])


def controls(folder):
    with np.load(folder/'trace.npz') as z:
        losses=prev.bpc(z['online'][:,:,0])
    return {rule:scan(losses,rule) for rule in ('Loss','Rolling')}


def decision(arms,plain,off):
    reference=arms['Permanent']
    results={}
    for rule in ('Rolling','Loss'):
        a=arms[rule]
        t=a['trigger']
        start,mid,end=[a['probes'][str(n)] for n in (off,off+MIXED,N)]

        def matches(b):
            other=b['probes'][str(N)]
            s=-.03 if b is arms['Single'] else .03
            return (end['play']['pair']<=other['play']['pair']+s
                    and end['story']['pair']<=other['story']['pair']+.03
                    and all(a['online'][k]['pair']<=b['online'][k]['pair']+.03 for k in LIVE))

        gates=dict(timely=plain[rule] is None and t is not None and off<t<=off+128,
                   acquire=mid['play']['pair']<=start['play']['pair']-.03,
                   retain=end['play']['pair']<=mid['play']['pair']+.03,
                   story=max(mid['story']['pair'],end['story']['pair'])<=start['story']['pair']+.03,
                   single=matches(arms['Single']),permanent=matches(reference))
        gates['passed']=all(gates.values())
        gates['saved']=gates['passed'] and a['cost']['targets']<reference['cost']['targets']
        results[rule]=gates
    return results


def main(prior,root):
    previous=read(prior/'summary.json')
    plain,cases,choices,labels={},{},{},{}
    with np.load(root/'data.npz') as z:
        flags={'Fresh':z['fresh_labels'],'Early':z['shakespeare'],'Late':z['shakespeare']}
    for o in ORDERS:
        plain[o]=dict(Plain=controls(prior/o/'Plain'/'Monitor'), Control=controls(root/o/'Control'/'Monitor'))
        for name,f in flags.items():
            key=o+'/'+name
            choices[key]={}
            labels[key]=''.join(map(str,f.astype(int)))
            arms={}
            for arm in ARMS:
                if name!='Fresh' and arm!='Rolling':
                    a=previous['cases'][key]['arms'][arm]
                    end=N if a['trigger'] is None else a['trigger']
                    a['cost']['checks']=sum(due(n,arm) for n in range(1,end+1)) if arm=='Loss' else 0
                    folder=prior/o/name/arm
                else:
                    folder=root/o/name/arm
                    a=evaluate(folder,name,f)
                arms[arm]=a
                with np.load(folder/'trace.npz') as z:
                    choices[key][arm]=''.join(map(str,z['updates']))
            control='Control' if name=='Fresh' else 'Plain'
            off=OFFSETS[name]
            gates=decision(arms,plain[o][control],off)
            cases[key]=dict(offset=off,arms=arms,gates=gates)
            print(key,plain[o][control],gates)
    result=dict(plain=plain,cases=cases)
    save(root/'summary.json',result)
    template=Path(__file__).with_suffix('.html.in').read_text()
    payload=dict(result=result,choices=choices,labels=labels)
    (root/'comparison.html').write_text(template.replace('@DATA@',json.dumps(payload,allow_nan=False)))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
