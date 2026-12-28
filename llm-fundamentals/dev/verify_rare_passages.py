"""F130. Independent sequential reconstruction from each observed loss."""
from collections import deque
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def exceed(history,post,width):
    mean=math.fsum(history)/256
    limit=mean+width*math.sqrt(math.fsum((v-mean)**2 for v in history)/255)
    return post>limit


def reconstruct(loss):
    a,b=[],[]
    rows={k:[] for k in ['Mean','Suffix','Both','Twice','Four']}
    counters={'Suffix':deque(maxlen=128),'Both':deque(maxlen=128)}
    peaks={'Suffix':0,'Both':0}
    for t,row in enumerate(loss,1):
        x=math.fsum(row[:32])/(32*math.log(2))
        y=math.fsum(row[32:])/(96*math.log(2))
        if len(b)>=256:
            hard=exceed(b[-256:],y,3.)
            both=hard and exceed(a[-256:],x,3.)
            for k,v in [('Suffix',hard),('Both',both)]:
                if v:
                    rows[k].append(t)
                counters[k].append(int(v))
                peaks[k]=max(peaks[k],sum(counters[k]))
            if sum(counters['Both'])>=2:
                rows['Twice'].append(t)
            if sum(counters['Suffix'])>=4:
                rows['Four'].append(t)
        a.append(x)
        b.append(y)
        if t>=288 and exceed(b[-288:-32],math.fsum(b[-32:])/32,5*math.sqrt(1/256+1/32)):
            rows['Mean'].append(t)
    return rows,peaks


def verify(old,abrupt,gradual,out):
    summary=read(out/'summary.json')
    saved=read(out/'events.json')
    assert set(saved)==set(summary['cases']) and len(saved)==14
    record={}
    for k in ('SG','GS'):
        for root,name,part,arm,start in (
             (old,'Early','Early','Single',4052),(old,'Late','Late','Single',4084),
             (old,'Plain','Plain','Monitor',None),(abrupt,'Fresh','Fresh','Single',4068),
             (gradual,'Gradual','Gradual','Single',4068),
             (abrupt,'FreshControl','Control','Monitor',None),
             (gradual,'GradualControl','Control','Monitor',None)):
            key=k+'/'+name
            info=summary['cases'][key]
            with np.load(root/k/part/arm/'trace.npz') as z:
                loss=z['online'][:,:,0]
                assert z['updates'].sum()==0 and (z['online'][:,:,1]<0).all()
            assert loss.shape==(16384,128) and np.isfinite(loss).all()
            assert sha256(loss.tobytes()).hexdigest()==info['source']
            signals,peaks=reconstruct(loss)
            assert signals==saved[key]['events'] and peaks==info['maximum'],key
            play=[]
            if start:
                paired=abrupt if name in ('Early','Late') else root
                with np.load(paired/'data.npz') as z:
                    if name in ('Early','Late'):
                        flags=z['shakespeare']
                        play=[start+1+i for i,b in enumerate(flags) if b]
                    else:
                        play=[i+1 for i,(a,b) in enumerate(zip(z[name],z['Control'],strict=True))
                              if not np.array_equal(a,b)]
                assert len(play)==2048
                assert read(paired/k/name/'Rolling'/'state.json')['trigger']==info['hits']['Mean']
            assert play==saved[key]['play']
            assert info['first']==(play or [None])[0] and info['offset']==start
            assert info['in128']==(sum(i-start<=128 for i in play) if start else 0)
            first={r:(v or [None])[0] for r,v in signals.items()}
            assert first==info['hits'] and info['counts']=={r:len(signals[r]) for r in peaks}
            assert info['delays']=={r:(t-start if start and t else None) for r,t in first.items()}
            record[key]=(first,start)
            print(key,'all',len(loss),'causal observations verified',flush=True)
    for rule in ('Mean','Suffix','Both','Four','Twice'):
        unexpected=set()
        timely=0
        available=True
        for key,(first,start) in record.items():
            alert=first[rule]
            if alert and (not start or alert<=start):
                unexpected.add(key)
            if start:
                if alert and start<alert<=start+128:
                    timely+=1
                elif not (key.endswith('Gradual') and alert and start<alert<=start+1024):
                    available=False
        check=summary['criteria'][rule]
        assert timely==check['within'] and set(check['unsafe'])==unexpected
        assert check['passed']==(timely==8 and not unexpected)
        assert check['useful']==(available and not unexpected)
    preferred=[]
    for r in ('Twice','Four','Both','Suffix'):
        item=summary['criteria'][r]
        if item['useful']:
            preferred.append((not item['passed'],r))
    assert summary['chosen']==(min(preferred,key=lambda x:x[0])[1] if preferred else None)
    assert (out/'comparison.html').read_text().count(json.dumps([summary,saved]))==1
    print('Verified all records, controls, criteria, selection and page.')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Require assertions')
    verify(*map(Path,sys.argv[1:]))
