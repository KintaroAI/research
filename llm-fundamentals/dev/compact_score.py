"""F129. Count values at each phase and compare with F125."""
import json
from pathlib import Path
import sys

import numpy as np

from compact_split import W, job, prev, ARMS, REFERENCE, ORDERS, STREAMS, schedule, read, save, N
from rolling_loss import OFFSETS, MIXED
from notice_score import intervals, serve, LIVE
from rolling_score import decision


def assess(folder,name,flags):
    meta=read(folder/'state.json')
    counts=meta['counts']
    t=meta['trigger']
    with np.load(folder/'trace.npz') as z:
        w=z['updates']
        live=serve(z['online'],intervals(OFFSETS[name],flags),w)
    regions=dict(story=slice(prev.PROBE),play=slice(prev.PROBE,None))
    probes={str(n):serve(np.load(folder/f'test_{n:05}.npy'),regions) for n in schedule(name)}
    cost=dict(first=N-int(w.sum()),second=int(w.sum()),snapshots=meta['copies'],monitor=0,
              targets=128*(2*N-t),checks=t-287,switches=int(np.count_nonzero(np.diff(w))),
              served_bytes=counts['bytes'],workspace_bytes=12*counts['weights'],weights=counts['weights'])
    return dict(trigger=t,probes=probes,online=live,cost=cost)


def gates(a,arms,off,quiet):
    full=arms['Rolling']
    tests=decision(dict(arms,Rolling=a),quiet,off)['Rolling']
    gaps={k:a['online'][k]['pair']-full['online'][k]['pair'] for k in LIVE}
    endpoints=[str(n) for n in (off+MIXED,N)]
    gaps.update({k+n:a['probes'][n][k]['pair']-full['probes'][n][k]['pair']
                 for n in endpoints for k in ('story','play')})
    tests['rolling']=all(a['online'][k]['pair']<=full['online'][k]['pair']+.03 for k in LIVE)
    tests['rolling'] &= all(a['probes'][n][k]['pair']<=full['probes'][n][k]['pair']+.03
                            for n in endpoints for k in ('story','play'))
    tests['storage']=all(a['cost'][k]<=.85*full['cost'][k]
                         for k in ('weights','workspace_bytes','served_bytes'))
    tests['passed']=all(tests.values())
    return dict(tests=tests,gaps=gaps,worst=max(gaps.values()))


def main(prior,root):
    assert job.te.digest((prior/'summary.json').read_bytes())==REFERENCE
    earlier=read(prior/'summary.json')
    results={}
    with np.load(prior/'data.npz') as z:
        for o in ORDERS:
            for name in STREAMS:
                key=o+'/'+name
                original=earlier['cases'][key]['arms']
                arms={k:original[k] for k in ('Single','Permanent','Rolling','Loss')}
                for k,a in arms.items():
                    a['cost']['weights']=W*(1+int(a['trigger'] is not None))
                flags=z['fresh_labels' if name=='Fresh' else 'shakespeare']
                for k in ARMS:
                    arms[k]=assess(root/o/name/k,name,flags)
                off=OFFSETS[name]
                quiet=earlier['plain'][o]['Control' if name=='Fresh' else 'Plain']
                verdict={k:gates(arms[k],arms,off,quiet) for k in ARMS}
                results[key]=dict(offset=off,arms=arms,gates=verdict)
                print(key,[(k,g['tests']['passed'],g['worst']) for k,g in verdict.items()])
    passing=[k for k in ARMS if all(a['gates'][k]['tests']['passed'] for a in results.values())]
    summary=dict(cases=results,passing=passing)
    save(root/'summary.json',summary)
    page=Path(__file__).with_suffix('.html.in').read_text()
    (root/'comparison.html').write_text(page.replace('@DATA@',json.dumps(summary,allow_nan=False)))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
