"""F336. Search the frozen F331 neighborhoods by visiting only retained branches."""
from pathlib import Path
import sys
import numpy as np

import beam_index as tree
import beam_probe as measure
import fresh_gallery as fg
import keyrate_codec as codec
from widerate_data import book,dictionary
from subword_countwords import store
from audit257 import digest,load
from subword_holdout import write

HERE=Path(__file__).resolve().parent
SPEC=HERE.parent/'tasks/00324-subword-beam.json'
MODULES=('beam_index','beam_probe','subword_beam','audit336','test_subword_beam','fresh_gallery',
         'keyrate_codec','widerate_data','subword_countwords','breadth_probe','audit257','audit327','subword_holdout')


def inputs(root):
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    meta=dict(spec_sha256=digest(SPEC),code={k:digest(HERE/(k+'.py')) for k in MODULES},numpy=np.__version__)
    p,c,r={},{},{}
    for i,k in [(286,'keyrate'),(328,'fresh'),(331,'neighborhood')]:
        a=p[i]=root/f'exp_{i:05d}'/('001_'+k)
        meta['f'+str(i)]=digest(a/'verified.json')
        r[i],c[i]=load(a/'verified.json'),load(a/'setup.json')
        assert r[i]==load(a/'scores.json') and digest(a/'setup.json')==r[i]['setup']
        for name,h in meta['code'].items():assert h==c[i]['code'].get(name,h)
    assert c[331]['f328']==meta['f328'] and c[331]['f286']==meta['f286']
    assert r[331]['decision']==r[328]['decision']=='success'
    assert all(not v['hits'] for v in c[328]['history'][-1]['training'].values())
    assert digest(p[328]/'panel.npz')==c[328]['panel']
    assert digest(p[331]/'messages.npz')==r[331]['messages']
    assert digest(p[331]/'traces.npz')==r[331]['traces']
    name=dictionary('Synopsis',48)
    assert digest(p[286]/name)==r[286]['raw'][name]
    d=dict(np.load(p[328]/'panel.npz'))
    packet=np.load(p[331]/'messages.npz')['Fit'][:768]
    table=book(p[286],'Synopsis',48)
    x,ids=codec.read(packet,table)
    np.testing.assert_array_equal(codec.pack(ids),packet)
    truth=np.load(p[331]/'traces.npz')['Fit'][0,1]
    order=np.lexsort((d['row'].ravel(),d['shard'].ravel()))
    sides=[order[d['pos'].ravel()[order]==i] for i in (4,11)]
    labels=d['word'].ravel()+np.arange(768)%8*4
    return meta,packet,table,x,sides,labels,truth,d


def use(table,packet,ids,query):
    # Materialize only scored keys, with duplicates across queries permitted.
    out=np.empty(ids.shape,'f8')
    for start in range(0,len(ids),16):
        chunk=slice(start,start+16)
        z,_=codec.read(packet[ids[chunk]].reshape(-1,48),table)
        out[chunk]=np.einsum('ij,ikj->ik',query[chunk],z.reshape(-1,ids.shape[1],512))
    return out


def check_case():
    bank=np.repeat(np.eye(128),3,axis=0)
    good=tree.index(bank,'Order',0)
    wrong=(good[0],-good[1])
    for t,expected in ((good,True),(wrong,False)):
        _,ids=tree.search(bank,t,1)
        vals=tree.dot(bank,bank,ids)
        assert np.all((vals.max(1)==1)==expected)
    assert tree.cost(8)==(78,24)
    for b in tree.BEAMS:
        visits,touched=tree.search(bank,good,b)
        assert np.all(np.diff(np.sort(touched,axis=1),axis=1)>0)
        assert np.all(np.diff(np.sort(visits,axis=1),axis=1)>0)
    measure.controls()


def run(mode,out,root):
    setup,packet,table,x,sides,labels,truth,d=inputs(root)
    pre=mode=='preflight'
    replay=mode=='verify'
    out.mkdir(parents=True,exist_ok=True)
    if pre:
        check_case()
        fg.controls(d)
    else:
        prior=load(out/'setup.json')
        assert prior.pop('observations') and setup==prior
    beams=(128,) if pre else tree.BEAMS
    rows={b:{k:np.full((768,2),np.nan) for k in (*tree.KINDS,'SameCost','SameLeaves')} for b in beams}
    rng=np.random.default_rng(3365)
    files={}
    for j in (0,1):
        dst,src=sides[j],sides[1-j]
        q,bank=x[src],x[dst]
        plain=q@bank.T
        flat,precision=measure.score(plain,np.tile(np.arange(384),(384,1)),labels[dst],labels[src])
        np.testing.assert_allclose(precision,truth[src],atol=1e-12)
        rand=np.array([rng.permutation(384) for _ in src],dtype='<i2')
        for k in (*tree.KINDS,'Random'):
            payload=dict(dst=dst,src=src)
            if k!='Random':
                index=tree.index(bank,k,j)
                payload.update(leaves=index[0],summary=index[1])
            for b in beams:
                if k=='Random':
                    n,m=tree.cost(b)
                    tasks=[('SameCost',rand[:,:min(n+m,384)]),('SameLeaves',rand[:,:m])]
                else:
                    visits,idx=tree.search(q,index,b)
                    payload[f'visits{b}']=visits
                    tasks=[(k,idx)]
                for name,ids in tasks:
                    # The full matrix and labels only check the returned results below.
                    sim=use(table,packet[dst],ids,q)
                    np.testing.assert_allclose(sim,np.take_along_axis(plain,ids,axis=1),atol=1e-12)
                    scores=measure.score(sim,ids,labels[dst],labels[src],flat)
                    if b==128:
                        np.testing.assert_allclose(scores[:,0],1.)
                        np.testing.assert_allclose(scores[:,1],truth[src])
                    rows[b][name][src]=scores
                    payload[name+str(b)]=ids
                    payload[name+'sim'+str(b)]=sim
            if not pre:files[k+str(j)]=store(out,k+str(j),payload,replay)[0]
    if pre:
        tests=dict(references=768,layout=768,perfect=768,cluster=384,paths=3072,counts=8)
        setup['observations']=[dict(group=k,metric='errors',value=0,count=v) for k,v in tests.items()]
        print('All exhaustive paths agree.',truth.mean())
        return write(out/'setup.json',setup)
    report={}
    for b,methods in rows.items():
        assert all(np.isfinite(x).all() for x in methods.values())
        report[str(b)]={k:measure.summary(v) for k,v in methods.items()}
        print(b,tree.cost(b),{k:np.round(v.mean(0),4).tolist() for k,v in methods.items()})
    res=dict(setup=digest(out/'setup.json'),raw=files,views=report,flat=float(truth.mean()),
             **measure.decision(rows[8],truth))
    print(res['decision'])
    if replay:assert res==load(out/'scores.json')
    write(out/('verified.json' if replay else 'scores.json'),res)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    run(sys.argv[1],*map(Path,sys.argv[2:]))
