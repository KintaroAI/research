"""Independent replay of the F131 alert, clocks, forecast costs and success criteria."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

import verify_rolling_loss as v
from verify_rolling_loss import (past, teach, read, load, archive, fingerprint, losses, identical,
                                 END, MIX, SIZE)

INPUTS=(
 'ceff3f9c6c2dadfe18193962f872ac1744cf960c0c3a968d71c457d9b5ec6c16',
 '548939f540389ec9fb44a844cfb3f6c2ad6b5bce9186f4ec8ecd71202ab576b7',
 '78d0f5c354a9a94982a9bd08d82a10581640e3e83163d204c7d9c658777c9ba0',
 '33b5d0b962f261643d4fdfa033bd45ac9223f12149cdef2543217c555ff6db58')
TIMING='d96540dc7ceea7e1dd83b05e36acb204fcc91b183a8eb059b919b607eebdacbe'
TRIALS=[(o,k) for o in ('SG','GS') for k in ('Early','Late','Fresh','Gradual')]+[('02','Fresh'),('03','Fresh')]


def crossing(raw):
    """Vectorized reconstruction from an uninterrupted one-reader trajectory."""
    pairs=[]
    for window in (slice(32),slice(32,128)):
        observed=raw[:,window].mean(axis=1,dtype=float)
        a=np.lib.stride_tricks.sliding_window_view(observed,257)
        mu=a[:,:-1].mean(axis=1)
        residual=a[:,:-1]-mu[:,None]
        deviation=np.sqrt(np.einsum('ij,ij->i',residual,residual)/255.)
        pairs.append(a[:,-1]>mu+3*deviation)
    hits=np.flatnonzero(pairs[0]&pairs[1])+257
    found=hits[1:][np.diff(hits)<128]
    return int(found[0]) if len(found) else None


def trajectory(folder,order,name,train,tests,labels,single,versions):
    with np.load(single/'trace.npz') as z:
        reference=z['online'][:,:,0]
    t=crossing(reference)
    meta,hashes=v.manifest(folder,order,name,'Twice')
    versions.add((meta['source'],meta['torch']))
    stop=t or END
    assert meta['trigger']==t and meta['alerts']==({'Twice':t} if t else {})
    assert meta['checks']==stop-256
    values=archive(folder/'trace.npz')
    raw=values['online']
    assert raw.shape==(END,128,2) and (raw[:stop,:,1]==-1).all()
    losses(raw[:,:,0],(END,128))
    identical(raw[:stop+1,:,0],reference[:stop+1],'shared predictions')
    chosen=np.zeros(END,np.uint8)
    if stop<END:
        losses(raw[stop:],(END-stop,128,2))
        costs=raw[stop:].sum(axis=1,dtype=float)
        chosen[stop:]=costs[:,1]<costs[:,0]
    identical(chosen,values['updates'],'all choices')
    opening=fingerprint(load(single/'00000.pt'))
    initial=teach.one(opening,0)
    held,probes={},{}
    regions=dict(story=np.arange(506),play=np.arange(506,1012))
    for n in v.points(name):
        joined=t is not None and n>=t
        held[n]=losses(np.load(folder/f'test_{n:05}.npy'),(1012,128,1+int(joined)))
        probes[str(n)]=past.evaluate(held[n],regions,0 if joined else None)
        if not joined:
            identical(held[n],np.load(single/f'test_{n:05}.npy'),'common frozen probes')
            assert hashes[f'{n:05}.pt']==fingerprint(load(single/f'{n:05}.pt'))
    copies=tuple(range(0,stop,64))
    v.clocks(initial,meta,hashes,chosen,copies,held)
    v.samples(folder,t,raw,train,tests,held)
    online=past.evaluate(raw,v.periods(name,labels),t,chosen)
    costs=past.charge(t,np.zeros(END,bool),copies,chosen,SIZE)
    assert costs['targets']==np.count_nonzero(raw>=0)
    costs['checks']=stop-256
    return dict(trigger=t,alerts=meta['alerts'],cost=costs,online=online,probes=probes),chosen


def judge(arms,start,first,ctl,baseline):
    a=arms['Twice']
    t=a['trigger']
    pre,mid,end=(a['probes'][str(i)] for i in (start,start+MIX,END))
    criteria=dict(timely=ctl is None and t is not None and first<=t<=start+128,
                  acquire=mid['play']['pair']<=pre['play']['pair']-.03,
                  retain=end['play']['pair']<=mid['play']['pair']+.03,
                  story=all(x['story']['pair']<=pre['story']['pair']+.03 for x in (mid,end)))
    for k in ('Single','Permanent','Rolling'):
        other=arms[k]
        ref=other['probes'][str(END)]
        delta=-.03 if k=='Single' else .03
        match=end['play']['pair']<=ref['play']['pair']+delta and end['story']['pair']<=ref['story']['pair']+.03
        match &= all(a['online'][g]['pair']<=other['online'][g]['pair']+.03 for g in ('story','play','mix','return'))
        criteria[k.lower()]=match or (k=='Rolling' and not baseline)
    criteria['saved']=all(value for k,value in criteria.items() if k!='rolling') and (
        a['cost']['targets']<arms['Permanent']['cost']['targets'])
    criteria['passed']=all(criteria.values())
    return criteria


def verify(old,abrupt,gradual,new,timing,root):
    assert sha256((timing/'summary.json').read_bytes()).hexdigest()==TIMING
    selected=read(timing/'summary.json')
    versions=set()
    for p,h in zip((old,abrupt,gradual,new),INPUTS,strict=True):
        assert sha256((p/'data.json').read_bytes()).hexdigest()==h
        assert {k:v.digest(a) for k,a in archive(p/'data.npz').items()}==read(p/'data.json')['sha256']
    cases,choices,labels={},{},{}
    for o,k in TRIALS:
        label=o+'/'+k
        prior=gradual if k=='Gradual' else abrupt if o in ('SG','GS') else new
        first=old if k in ('Early','Late') else prior
        single=first/o/k/'Single'
        ctl=first/o/('Plain' if first==old else 'Control')/'Monitor'
        with np.load(ctl/'trace.npz') as z:
            quiet=crossing(z['online'][:,:,0])
        ref=read(prior/'summary.json')
        relevant=ref[label] if k=='Gradual' else ref['cases'][label]
        passed=(relevant['gates'] if k=='Gradual' else relevant['gates']['Rolling'])['passed']
        arms={s:relevant['arms'][s] for s in ('Single','Permanent','Rolling')}
        inputs=archive(prior/'data.npz')
        flags=inputs[{'Fresh':'fresh_labels','Gradual':'labels'}.get(k,'shakespeare')]
        name='Fresh' if k=='Gradual' else k
        start=v.OFFSETS[name]
        onset=int(np.flatnonzero(flags)[0])+1+start
        labels[label]=''.join('1' if q else '0' for q in flags)
        choices[label]={}
        for s in arms:
            path=(prior if s=='Rolling' else first)/o/k/s
            with np.load(path/'trace.npz') as z:
                writes=z['updates']
                choices[label][s]=''.join(map(str,writes))
                assert int(writes.sum())==arms[s]['cost']['second']
                live=past.evaluate(z['online'],v.periods(name,flags),arms[s]['trigger'],writes)
                for g,x in live.items():
                    teach.progress.exact_fields(arms[s]['online'][g],x,str(path))
            for t in v.points(name):
                sample=np.load(path/f'test_{t:05}.npy')
                regions=dict(story=np.arange(506),play=np.arange(506,1012))
                test=past.evaluate(sample,regions,0 if sample.shape[-1]==2 else None)
                teach.progress.exact_fields(arms[s]['probes'][str(t)],test,str(path))
        trial,writes=trajectory(root/o/k/'Twice',o,name,inputs[k],inputs['tests'],flags,single,versions)
        if o in ('SG','GS'):
            assert selected['cases'][label]['hits']['Twice']==trial['trigger']
        arms['Twice']=trial
        choices[label]['Twice']=''.join(map(str,writes))
        gates=judge(arms,start,onset,quiet,passed)
        cases[label]=dict(arms=arms,offset=start,first=onset,control=quiet,comparison=passed,gates=gates)
        print(label,'verified trigger',trial['trigger'],'control',quiet,'gates',gates,flush=True)
    assert len(versions)==1
    summary=read(root/'summary.json')
    teach.progress.exact_fields(summary,dict(cases=cases),'F131')
    assert (root/'comparison.html').read_text().count(json.dumps(dict(result=summary,choices=choices,labels=labels)))==1
    print('Verified inputs, common histories, model and optimizer clocks, samples, forecasts, scores, gates and viewer.')


def compare(left,right):
    assert left.resolve()!=right.resolve()
    for o,k in TRIALS:
        a,b=(d/o/k/'Twice' for d in (left,right))
        name='Fresh' if k=='Gradual' else k
        assert v.manifest(a,o,name,'Twice')==v.manifest(b,o,name,'Twice')
        past.same_archive(a/'trace.npz',b/'trace.npz',('online','updates'))
        for p in a.glob('*.npy'):
            identical(np.load(p),np.load(b/p.name),p.name)
    for k in ('summary.json','comparison.html'):
        assert (left/k).read_bytes()==(right/k).read_bytes()
    print('All ten comparisons reproduced exactly, including retained states and scores.')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Checks require assertions')
    torch.set_num_threads(1)
    if sys.argv[1]=='--compare':
        compare(*map(Path,sys.argv[2:]))
    else:
        verify(*map(Path,sys.argv[1:]))
