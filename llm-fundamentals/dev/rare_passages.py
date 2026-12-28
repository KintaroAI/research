"""F130. Compress archived pre-update losses to a causal sequence of hard examples."""
import json
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

RULES=('Mean','Suffix','Both','Twice','Four')
PRIORITY=('Twice','Four','Both','Suffix')
ORDER=('SG','GS')
PINS=('ceff3f9c6c2dadfe18193962f872ac1744cf960c0c3a968d71c457d9b5ec6c16',
      '548939f540389ec9fb44a844cfb3f6c2ad6b5bce9186f4ec8ecd71202ab576b7',
      '78d0f5c354a9a94982a9bd08d82a10581640e3e83163d204c7d9c658777c9ba0')


def read(file):
    return json.loads(file.read_bytes())


def losses(raw):
    return np.stack([raw[:,:32].mean(axis=1,dtype=float),raw[:,32:].mean(axis=1,dtype=float)],axis=1)/np.log(2)


def tail(values,size,scale):
    """One strict comparison, offset to the end of the current observation."""
    n=256+size
    out=np.zeros(len(values),bool)
    if len(values)>=n:
        rows=np.lib.stride_tricks.sliding_window_view(values,n)
        base=rows[:,:256]
        out[n-1:]=rows[:,256:].mean(axis=1)>base.mean(axis=1)+scale*base.std(axis=1,ddof=1)
    return out


def recent(events):
    total=np.r_[0,np.cumsum(events)]
    ix=np.arange(1,len(total))
    return total[ix]-total[np.maximum(0,ix-128)]


def flag(values):
    pre,post=values.T
    suffix=tail(post,1,3.)
    both=suffix & tail(pre,1,3.)
    return dict(Mean=tail(post,32,15/16),Suffix=suffix,Both=both,
                Twice=recent(both)>=2,Four=recent(suffix)>=4)


def streams(roots):
    old,abrupt,gradual=roots
    for root,pin in zip(roots,PINS,strict=True):
        assert sha256((root/'data.json').read_bytes()).hexdigest()==pin
    with np.load(abrupt/'data.npz') as a, np.load(gradual/'data.npz') as g:
        flags=(a['shakespeare'],a['fresh_labels'],g['labels'])
    for o in ORDER:
        for name,root,part,offset,index in (
                ('Early',old,'Early',4052,0),('Late',old,'Late',4084,0),
                ('Fresh',abrupt,'Fresh',4068,1),('Gradual',gradual,'Gradual',4068,2),
                ('Plain',old,'Plain',None,0),('FreshControl',abrupt,'Control',None,1),
                ('GradualControl',gradual,'Control',None,2)):
            folder=root/o/part/('Single' if offset else 'Monitor')
            with np.load(folder/'trace.npz') as z:
                assert (z['online'][:,:,1]==-1).all() and not z['updates'].any()
                raw=z['online'][:,:,0].copy()
            assert raw.shape==(16384,128) and np.isfinite(raw).all() and raw.min()>=0
            # Compare to the actual F125/F127 promotion or to the unchanged single control.
            if offset:
                ref=(gradual if index==2 else abrupt)/o/part/'Rolling'
                trigger=read(ref/'state.json')['trigger']
            else:
                trigger=None if name=='Plain' else read(folder/'state.json')['alerts'].get('Rolling')
            yield o+'/'+name,raw,offset,flags[index],trigger


def measure(raw,offset,labels,trigger):
    values=losses(raw)
    signals=flag(values)
    rows={k:(np.flatnonzero(v)+1).tolist() for k,v in signals.items()}
    hits={k:next(iter(ids),None) for k,ids in rows.items()}
    assert hits['Mean']==trigger
    first=np.flatnonzero(labels)+offset+1 if offset else np.array([],int)
    delays={k:(t-offset if offset is not None and t else None) for k,t in hits.items()}
    stats=dict(offset=offset,first=int(first[0]) if offset else None,
               in128=int(np.sum(first<=offset+128)) if offset else 0,
               hits=hits,delays=delays,
               counts={k:len(rows[k]) for k in ('Suffix','Both')},
               maximum={k:int(recent(signals[k]).max()) for k in ('Suffix','Both')},
               source=sha256(raw.tobytes()).hexdigest())
    return stats,dict(events=rows,play=first.tolist())


def compare(cases):
    results={}
    for k in RULES:
        early=[name for name,v in cases.items() if v['hits'][k] and
               (v['offset'] is None or v['hits'][k]<=v['offset'])]
        arrivals=[v['delays'][k] for v in cases.values() if v['offset'] is not None]
        count=sum(t is not None and 0<t<=128 for t in arrivals)
        useful=all(v['delays'][k] and 0<v['delays'][k]<=(1024 if name.endswith('/Gradual') else 128)
                   for name,v in cases.items() if v['offset'])
        results[k]=dict(unsafe=early,within=count,passed=not early and count==len(arrivals),
                        useful=bool(not early and useful))
    pick=next((k for test in ('passed','useful') for k in PRIORITY if results[k][test]),None)
    return dict(cases=cases,criteria=results,chosen=pick)


def main(old,abrupt,gradual,out):
    cases,events={},{}
    for name,raw,offset,labels,t in streams((old,abrupt,gradual)):
        cases[name],events[name]=measure(raw,offset,labels,t)
        print(name,cases[name]['hits'],cases[name]['maximum'])
    report=compare(cases)
    print('Selection',report['chosen'],report['criteria'])
    out.mkdir(parents=True,exist_ok=False)
    for k,content in [('summary',report),('events',events)]:
        (out/(k+'.json')).write_text(json.dumps(content,allow_nan=False,indent=2)+'\n')
    page=Path(__file__).with_suffix('.html.in').read_text()
    (out/'comparison.html').write_text(page.replace('@DATA@',json.dumps([report,events],allow_nan=False)))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Checks require assertions')
    main(*map(Path,sys.argv[1:]))
