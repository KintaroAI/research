"""F558. Independent prices, scalar search, displacement, joint probabilities and decisions."""
from pathlib import Path
import sys
import hashlib
import numpy as np
from audit257 import load,digest
from recsa_partition import search,levels

eq=np.testing.assert_array_equal
def near(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=1e-10)


def combine(a,b,p=.5,n=32):
    left,right=[np.log2(w)-x.reshape(-1,n).cumsum(1) for w,x in ((1-p,a),(p,b))]
    return -np.diff(np.logaddexp2(left,right),axis=1,prepend=0.).reshape(a.shape)


def prices(f,rows,end):
    record={}
    for name in ('Local512','Local96','Local32','Tree','Far','Adjacent','Supplied'):
        if name=='Supplied' and end is None:
            continue
        h=hashlib.sha256()
        for j,x in enumerate(rows):
            for k,t in enumerate(range(16257,16385,32)):
                if name.startswith('Local'):
                    prompt=x[t-int(name[5:]):t+32]
                elif name=='Adjacent':
                    prompt=x[t-160:t+32]
                else:
                    i=min(15616,max(0,int(f['address'][j,k])//8*8-60))
                    if name=='Far':
                        i=(i+7808)%15617
                    if name=='Supplied':
                        i=max(0,int(end[j])-128)
                    assert i+128<=15744
                    prompt=np.concatenate((x[i:i+128],x[t-32:t+32]))
                h.update(prompt.tobytes())
        assert h.hexdigest()==str(f[name+'_sequence'])
        record[name]=(f[name+'_norm']-f[name+'_target'].astype(float))*np.log2(np.e)
        near(record[name],f[name])
    m=combine
    base=record['Local96']
    short=m(base,record['Local32'])
    local=m(record['Local512'],short,.25,128)
    old=m(record['Local512'],base,.25,128)
    read=m(base,record['Tree'])
    record.update(Local=local,Short=short,Read=read,OldShort=m(old,short,.25,128),
                  OldNested=m(old,read,.25,128),Protected=m(local,read,.125,128),
                  Carry=m(local,m(base,record['Tree'],.5,128),.125,128),
                  Near=m(local,m(base,record['Adjacent']),.125,128),
                  Shifted=m(local,m(base,record['Far']),.125,128))
    return record


def main(out):
    r=load(out/'verified.json')
    assert r==load(out/'scores.json') and digest(out/'setup.json')==r['setup']
    panel=dict(np.load(out/'panel.npz'))
    left,right=panel['source'][128:].T
    centers=np.floor(24+(np.arange(1024)+.5)*15696/1024).astype(int)
    scores={}
    for tag,sha in r['files'].items():
        assert sha==digest(out/(tag+'.npz'))
        f=dict(np.load(out/(tag+'.npz')))
        eq(f['hits'][:,:,0],f['address'])
        assert np.isin(f['hits'],centers).all() and (f['work']==126).all()
        for i,(k,q) in enumerate(zip(f['key'],f['query'],strict=True)):
            for name,x in (('key',k),('query',q)):
                assert hashlib.sha256(x.tobytes()).hexdigest()==f[name+'_hash'][i*256]
            tree=levels(k,'Group',0)
            for j,v in enumerate(q.astype('f8')):
                ix,n=search(tree,v)
                eq(centers[ix],f['hits'][i*256,j])
                assert n==126
        if tag=='Interrupted':
            chosen=f['address']
        s=r['summary'][tag]
        assert s['work']==2048*4*126
        value=prices(f,panel[tag][128:],right if tag=='Interrupted' else None)
        for name,row in value.items():
            near(row.mean(),s['cost'][name])
        diff=value['Protected']-value['Local']
        near([diff.max(),diff.sum(1).max()],[s['peak'],s['worst']])
        assert (diff.sum(1)>0).sum()==s['harmed']
        assert diff.sum(1).max()<=-np.log2(.875)+1e-9
        assert (value['Protected']-value['Local512']).sum(1).max()<=-np.log2(.875*.75)+1e-9
        scores[tag]={k:v.mean(1) for k,v in value.items()}
        print('F558 CPU sample search and prompt costs verified',tag,flush=True)
    x,y,z=[scores[t] for t in ('Interrupted','Removed','Intact')]
    d={k:x[n]-x['Protected'] for k,n in [('gain','Local'),('adjacent','Near'),('far','Shifted'),
                                        ('original','OldShort'),('refresh','Carry')]}
    for tag,arm in [('intact',z),('removed',y)]:
        d[tag]=arm['Local']-arm['Protected']
        d[tag+'512']=arm['Local512']-arm['Protected']
    d['specific']=d['gain']-d['removed']
    idx=np.random.default_rng(5581).integers(2048,size=(5000,2048),dtype='i4')
    for k,v in d.items():
        near(r['ci'][k],[v.mean(),*np.percentile(v[idx].mean(1),[2.5,97.5])])
    begin=np.clip(chosen//8*8-60,0,15616)
    touched=(begin<right[:,None])&(begin+128>left[:,None])
    width=np.array([v['width'] for v in load(out/'rows.json')[128:]])
    for w,record in r['gaps'].items():
        good=width==int(w)
        assert record['touched']==touched[good].sum()
        assert record['stories']==touched[good].any(1).sum()
        near(record['gain'],d['gain'][good].mean())
    tests=dict(gain=.02,far=.01,adjacent=.01,specific=.01,intact=-.005,removed=-.005,
               intact512=-.005,removed512=-.005)
    for label,criteria in [('decision',tests),('refresh',dict(refresh=.005))]:
        ok=limit=True
        for name,bound in criteria.items():
            v=r['ci'][name]
            ok &= v[0]>=bound
            limit &= v[1]>0 if bound>0 else v[1]>=bound
        assert r[label]==('negative' if not ok else 'success' if limit else 'inconclusive')
    assert r['inputs']==4*(512+96+32+160+124) and r['forecasts']==512
    print('Verified posterior bounds, gains, removals, distance and decisions.')


if __name__=='__main__':
    assert __debug__
    main(Path(sys.argv[1]))
