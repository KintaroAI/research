"""F564. Independent timeline arithmetic, evidence accumulation, cropping and intervals."""
from pathlib import Path
import hashlib
import sys
import numpy as np
from audit558 import eq,near,combine,load,digest
from recsa_partition import search,levels


def price(f,x,end):
    targets=16385-end[:,None]+32*np.arange(16)
    idx=np.arange(len(x))[:,None,None]
    eq(f['target'],x[idx,targets[:,:,None]+np.arange(32)].reshape(-1,512))
    z={}
    begin=np.clip(f['address']//8*8-60,0,15616)
    assert np.all(f['work']==126)
    centers=np.floor(24+(np.arange(1024)+.5)*15696/1024).astype(int)
    assert np.isin(f['address'],centers).all()
    for i,(k,q) in enumerate(zip(f['key'],f['query'],strict=True)):
        assert hashlib.sha256(k.tobytes()).hexdigest()==f['key_hash'][256*i]
        assert hashlib.sha256(q.tobytes()).hexdigest()==f['query_hash'][256*i]
        tree=levels(k,'Group',0)
        for j,v in enumerate(q.astype('f8')):
            hit,n=search(tree,v)
            assert n==126 and centers[hit[0]]==f['address'][256*i,j]
    for name,n in [('V96',96),('V512',512),('Local32',32),('Local96',96),('Local512',512),('Tree',32)]:
        h=hashlib.sha256()
        seen=name.startswith('V')
        for i,row in enumerate(x):
            for j,t in enumerate(targets[i]):
                if seen and j%4:
                    continue
                if name=='Tree':
                    a=begin[i,j]
                    h.update(row[a:a+128].tobytes())
                h.update(row[t-n:t+(0 if seen else 32)].tobytes())
        assert h.hexdigest()==str(f[name+('_hash' if seen else '_sequence')])
        z[name]=(f[name+'_norm']-f[name+'_target'].astype(float))*np.log2(np.e)
        near(z[name],f[name])
    l=combine(z['Local512'],combine(z['Local96'],z['Local32']),.25,128)
    near(l,f['Local'])
    read=combine(z['Local96'],z['Tree'])
    visible=(z['V96']-z['V512']).sum(1)
    earlier=(z['Local96']-z['Local512']).reshape(-1,4,32).sum(2)
    for name,t in [('History',4.),('Equal',0.),('Always',np.inf)]:
        take=np.stack([visible+earlier[:,:j].sum(1)<t for j in range(4)],1)
        eq(take,f[name+'_calls'])
        alternative=np.where(take.repeat(32,1),read,l)
        issued=combine(l,alternative,.125,128)
        near(issued,f[name])
        assert (issued-z['Local512']).mean(1).max()<.005


def audit(out,root):
    r=load(out/'verified.json')
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    base=root/'exp_00558/001_protected'
    corpus=np.memmap(root/'exp_00257/001_corpus/train.bin',mode='r',dtype='<u2')
    appendix=corpus[374000000+128*128:374000000+2176*128].reshape(-1,128)
    rng=np.random.default_rng(5641)
    end=np.concatenate([rng.permutation(np.arange(384,512)) for _ in range(17)])[128:]
    eq(np.bincount(end-384),np.full(128,16))
    left=np.array([a['length']-a['cut'] for a in load(base/'rows.json')[128:]])
    panel=dict(np.load(base/'panel.npz'))
    costs={}
    for tag,h in r['files'].items():
        assert digest(out/(tag+'.npz'))==h
        f=dict(np.load(out/(tag+'.npz')))
        ref=dict(np.load(root/'exp_00563/001_lookback'/(tag+'.npz')))
        eq(end,f['end'])
        eq(left,f['left'])
        x=np.column_stack((panel[tag][128:],appendix))
        price(f,x,end)
        refcost=costs[tag]={}
        table=r['table'][tag]
        assert table['work']==2048*16*126
        for zone,b,n in [('whole',end*0,512),('ending',end-128,128),('resume',end-left,32)]:
            idx=b[:,None]+np.arange(n)
            def select(v):
                return np.take_along_axis(v.reshape(-1,512),idx,1)
            if zone=='ending':
                eq(select(f['target']),panel['target'][128:])
            c=refcost[zone]={}
            for name,value in table[zone].items():
                y=f[name[:-5]+'_calls'].repeat(32,1) if name.endswith('Share') else f[name]
                c[name]=select(y).mean(1)
                near(c[name].mean(),value)
        s=refcost['ending']
        gain=s['Local']-s['History']
        near([gain[end//32==z].mean() for z in range(12,16)],table['phase'])
        assert (gain< -1.e-10).sum()==table['harmed']
        refcost['ref']=(ref['Local']-ref['History']).mean(1)
        if tag=='Interrupted':
            lo,hi=panel['source'][128:].T
            opened=np.clip(f['address']//8*8-60,0,15616)
            visited=(opened+128>lo[:,None])&(opened<hi[:,None])
            after=np.arange(0,512,32)[None,:]-end[:,None]+left[:,None]
            for name,v in r['contact'].items():
                mask=visited&f[name+'_calls'].reshape(-1,16)&(after>=0)&(after<left[:,None])
                lag=np.array([u[z][0] for u,z in zip(after,mask) if z.any()])
                assert v==dict(stories=len(lag),median=float(np.median(lag)),within64=int((lag<=64).sum()))
        print('CPU chronology, samples and prices checked',tag,flush=True)
    x,y,z=[costs[k] for k in ('Interrupted','Removed','Intact')]
    def against(v,n='Local512',a='History',t='ending'):
        return v[t][n]-v[t][a]
    g=against(x,'Local')
    a=against(x,'Local','Always')
    both=g-against(y,'Local')
    d=dict(gain=g,always=a,contrast=both,extra=g-a,skips=1-z['ending']['HistoryShare'],
           margin=g-.8*a,retain=g-.6*x['ref'],specific=both-.6*(x['ref']-y['ref']),
           intact=against(z),removed=against(y),full_intact=against(z,t='whole'),full_removed=against(y,t='whole'))
    idx=np.random.default_rng(5642).integers(2048,size=(5000,2048),dtype='i4')
    for name,u in d.items():
        near([u.mean(),*np.percentile(u[idx].mean(1),[2.5,97.5])],r['ci'][name])
    tests=dict(retain=0.,specific=0.,intact=-.005,removed=-.005,full_intact=-.005,full_removed=-.005)
    for label,criteria in [('decision',tests),('gate',dict(skips=.4,margin=0.))]:
        ok=all(d[k].mean()>=v for k,v in criteria.items())
        clear=all(r['ci'][k][1]>=v for k,v in criteria.items())
        assert r[label]==('negative' if not ok else 'success' if clear else 'inconclusive')
    print('F564 verified all phase results, paired estimates and decisions')


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:3]))
