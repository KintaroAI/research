"""F408. Independent payload accounting, two candidate selection and sequence probabilities."""
from pathlib import Path
import sys
import numpy as np
from audit257 import load,digest

eq=np.testing.assert_array_equal


def check(x,m):
    rng=np.random.default_rng(4081)
    draws=np.hstack([x[rng.integers(3840,size=(50,3840))].sum(1) for _ in range(100)])
    np.testing.assert_allclose([x.mean(),*np.percentile(draws,[2.5,97.5])/3840],
                               [m['mean'],*m['ci']],rtol=0,atol=1e-11)


def payload(source,banks,a,s):
    n=len(source)
    eq(a['Exact'],source)
    eq(a['Tail'],source[:,10:])
    for name,width in [('Exact',112),('Root',96),('Tail',95)]:
        raw=a[name+'Wire']
        assert raw.shape==(n,width) and raw.dtype==np.uint8
        if name=='Root':continue
        bits=np.unpackbits(raw,axis=1,bitorder='little')
        k=a[name].shape[1]*14
        assert not bits[:,k:].any()
        eq(np.sum(bits[:,:k].reshape(n,-1,14)*2**np.arange(14),axis=-1),a[name])
    h=a['stream'].tobytes()
    assert len(a['offset'])==n and a['offset'].nbytes==4*n
    assert int(a['offset'][0])==10000
    table=h[:10000]
    lens=np.frombuffer(table,dtype='u1')[source].sum(1)
    size=(lens+7)//8+2
    eq(np.diff(np.r_[a['offset'],len(h)]),size)
    for start,amount in zip(a['offset'].tolist(),size.tolist()):
        assert int.from_bytes(h[start:start+2],'little')+2==amount
    for ix,v in zip(banks,s['banks'],strict=True):
        amt=size[ix].astype(int)+4
        assert v['book']==10000 and v['directory']==4*len(ix) and v['records']==len(ix)
        assert abs((amt.sum()+10000)/len(ix)-v['average'])<1e-10
        assert amt.max()==v['largest'] and (amt<=96).sum()==v['fit']
    right=(a['Root']==source)
    assert right.mean()==s['ids'] and right.all(1).sum()==s['intact'] and n==s['records']


def main(out,root):
    r=load(out/'verified.json')
    c=load(out/'setup.json')
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    for k,v in c['code'].items():assert digest(Path(__file__).with_name(k+'.py'))==v
    for k,v in r['raw'].items():assert digest(out/(k+'.npz'))==v
    p=root/'exp_00386/001_confirm'
    q=root/'exp_00392/001_donor'
    for path,name in [(p,'f386'),(q,'f392')]:
        assert digest(path/'verified.json')==c[name]
        for k,h in load(path/'verified.json')['raw'].items():assert digest(path/(k+'.npz'))==h
    with np.load(p/'bank.npz') as b:banks,order=b['bank'],b['query']
    a=dict(np.load(out/'reads.npz'))
    with np.load(p/'panel.npz') as z:
        source=np.vstack([z['active'][256:,:64],z['fill'][256:]])
    payload(source,banks,dict(np.load(out/'payload.npz')),r['storage'])
    with np.load(p/'trace.npz') as z:
        eq(a['candidates'],np.take_along_axis(banks[:,None,:],z['tree'][:,:,:2],axis=2).reshape(-1,2))
        eq(a['reference'],z['reference'])
    eq(a['order'],order.ravel())
    groups=['present','missing']
    with np.load(q/'reads.npz') as z:
        for k in ['suffix',*groups]:eq(z[k],a[k])
        eq(z['Tree'],a['Exact'])
        eq(z['accepted'],a['ExactAccept'])
    policy=load(p/'setup.json')['rules']['Two']
    ix=np.arange(7680)
    values={}
    for arm in ['Exact','Root','Tail','RootFixed','TailFixed']:
        tag=arm if not arm.endswith('Fixed') else 'Exact'
        obs=a[tag+'Observed']
        summed=obs.sum(2)
        rank=(summed[:,1]<summed[:,0]).astype(int)
        eq(rank,a[tag+'Rank'])
        gain=a['reference'].sum(1)-obs[ix,rank,32:].sum(1)
        features=np.column_stack((gain,abs(summed[:,0]-summed[:,1])))
        score=policy['beta'][0]+(((features-policy['mean'])/policy['sd'])*policy['beta'][1:]).sum(1)
        mask=score>policy['threshold']
        eq(mask,a[tag+'Accept'])
        stats=r['methods'][arm]
        ok=a['candidates'][ix,rank]==a['order']
        assert ok[a['present']].sum()==stats['correct'] and not ok[a['missing']].any()
        assert mask.sum()==stats['accepted']
        assert (mask!=a['ExactAccept']).sum()==stats['gate_changes']
        assert (rank!=a['ExactRank']).sum()==stats['changed']
        w=np.where(mask,.75,.0625)
        delta=(a['suffix']-a[arm]).sum(1)
        bits=np.logaddexp2(np.log2(1-w),delta+np.log2(w))/32
        values[arm]={k:bits[a[k]] for k in groups}
        for k in groups:check(values[arm][k],stats['saved'][k])
    for arm in ['Root','Tail']:
        test=r['tests'][arm]
        v=values[arm]
        for k in groups:
            check(v[k]-values[arm+'Fixed'][k],test['selection'][k])
            check(values['Root'][k]-values['Tail'][k],r['cross'][k])
        advantage=v['present']-.8*values['Exact']['present']
        check(advantage,test['margin'])
        ok=advantage.mean()>=0 and v['present'].mean()>0 and v['missing'].mean()>-.001
        recent=r['methods'][arm]['saved']
        precise=test['margin']['ci'][0]>0 and recent['present']['ci'][0]>0 and recent['missing']['ci'][0]>-.001
        assert test['decision']==('negative' if not ok else 'success' if precise else 'inconclusive')
    assert r['decision']==r['tests']['Root']['decision']
    print('Recounted byte costs, choices, probability mixtures, matched comparisons and decisions')


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
