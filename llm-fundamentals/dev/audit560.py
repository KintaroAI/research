"""F560. Literal ranked proposals and cumulative probabilities."""
import sys
from pathlib import Path
import hashlib
import numpy as np
from audit257 import load,digest
from audit558 import combine,near,eq


def scalar(hits,arm):
    if arm=='First':
        return hits[:,:,0],0
    result=np.zeros(hits.shape[:2],int)
    work=0
    for row in range(len(hits)):
        other=(row+len(hits)//2)%len(hits) if arm=='Wrong' else row
        for t in range(4):
            pool=[]
            for j in range(t,-1,-1):
                if arm=='Cluster' and j!=t:
                    continue
                items=hits[row if j==t else other,j]
                if arm=='Carry' and j<t:
                    items=items[:1]
                pool.extend((int(p),.5**(t-j)) for p in items)
            def support(pair):
                return sum(w for location,w in pool if pair[0]-96<=location<=pair[0]+96)
            result[row,t]=max(pool,key=support)[0]
            work+=len(pool)**2
    return result,work//len(hits)


def audit(out,root):
    data=root/'exp_00558/001_protected'
    scores=load(out/'verified.json')
    assert scores==load(out/'scores.json') and digest(out/'setup.json')==scores['setup']
    panels=dict(np.load(data/'panel.npz'))
    cost={}
    start,end=panels['source'][128:].T
    for tag,sha in scores['files'].items():
        assert digest(out/(tag+'.npz'))==sha
        f=dict(np.load(out/(tag+'.npz')))
        base=dict(np.load(data/(tag+'.npz')))
        cost[tag]=dict(Local512=base['Local512'].mean(1))
        short=combine(base['Local96'],base['Local32'])
        local=combine(base['Local512'],short,.25,128)
        for name,summary in scores['summary'][tag].items():
            center,n=scalar(base['hits'],name)
            eq(center,f[name+'_address'])
            assert n==summary['pairs']==int(f[name+'_steps'])
            h=hashlib.sha256()
            first=np.clip(center//8*8-60,0,15616)
            for i,x in enumerate(panels[tag][128:]):
                for j,t in enumerate(range(16257,16385,32)):
                    a=first[i,j]
                    h.update(x[a:a+128].tobytes())
                    h.update(x[t-32:t+32].tobytes())
            assert h.hexdigest()==str(f[name+'_sequence'])
            raw=(f[name+'_norm']-f[name+'_target'].astype('f8'))/np.log(2.)
            if name=='First':
                near(raw,base['Tree'])
            total=combine(local,combine(base['Local96'],raw),.125,128)
            near(total,f[name])
            near(total.mean(),summary['cost'])
            extra=total-base['Local512']
            assert extra.mean(1).max()<.005
            near(extra.max(),summary['peak'])
            assert (extra.sum(1)>0).sum()==summary['harmed']
            assert (center!=base['address']).sum()==summary['changed']
            if tag=='Interrupted':
                touched=(first<end[:,None])&(first+128>start[:,None])
                eq(touched.sum(0),summary['first'])
                assert touched.sum()==summary['overlap'] and touched.any(1).sum()==summary['stories']
            cost[tag][name]=total.mean(1)
        print('F560 checked addresses, prices, read hashes',tag,flush=True)
    a,b,c=[cost[k] for k in ('Interrupted','Removed','Intact')]
    idx=np.random.default_rng(5601).integers(2048,size=(5000,2048),dtype='i4')
    for name,report in scores['ci'].items():
        gain=a['First']-a[name]
        changes=dict(gain=gain,cluster=a['Cluster']-a[name],wrong=a['Wrong']-a[name],
                     specific=gain+b[name]-b['First'],intact=c['Local512']-c[name],
                     removed=b['Local512']-b[name])
        for k,x in changes.items():
            near(report[k],[x.mean(),*np.percentile(x[idx].mean(1),[2.5,97.5])])
        if name in ('Cluster','Trail'):
            tests=dict(gain=.005,specific=.005,intact=-.005,removed=-.005)
            if name=='Trail':
                tests.update(wrong=.002,cluster=.002)
            point=interval=True
            for key,value in tests.items():
                point &= report[key][0]>=value
                interval &= report[key][1]>=value if value<0 else report[key][1]>0
            label='negative' if not point else 'success' if interval else 'inconclusive'
            assert scores['decision'][name]==label
    print('Verified F560 paired estimates and decisions')


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:3]))
