"""F351. Compare missing nouns, repeated nouns, raw rows and literal subword bags."""
from pathlib import Path
import sys
import numpy as np
import torch
import subword_grouping as prior
import word_hierarchy as tree
from subword_common import observations,write,digest,load
from subword_countwords import store

BASE=prior.base
SPEC=prior.HERE.parent/'tasks/00339-subword-origin.json'
FILES=prior.FILES+('subword_origin','test_subword_origin','audit351')
PIN='d324b686dcd429ab12897e219130fb02f382bab4507ebe1fb17fdd496e3c4d55'


def panel(p):
    a,b=(dict(np.load(p[j]/'panel.npz')) for j in (330,313))
    assert a['neutral']==b['neutral'] and set(a['doc'].flat).isdisjoint(b['doc'].flat)
    nouns=np.stack([z['markers'] for z in (a,b)]).reshape(-1)
    assert len(np.unique(nouns))==64
    ids=np.vstack([z['ids'].reshape(-1,16) for z in (a,b)])
    pos=np.concatenate([z['pos'].reshape(-1) for z in (a,b)])
    ix=np.stack([np.where(ids[np.arange(len(ids)),pos]==k)[0] for k in nouns])
    assert ix.shape==(64,24)
    np.testing.assert_array_equal(np.sort(ix.ravel()),np.arange(1536))
    neutral=ids.copy()
    neutral[np.arange(len(ids)),pos]=a['neutral']
    assert np.all((ids!=neutral).sum(1)==1)
    assert not np.isin(neutral[np.arange(len(ids)),pos],nouns).any()
    return ids,neutral,ix,nouns


def literal(ids,index):
    bags=np.zeros((len(ids),10000),np.uint8)
    bags[np.arange(len(ids))[:,None],ids]=1
    return tree.unit(bags[index].mean(1))


def cases(p,name,neutral,idx,nouns):
    with np.load(p[326]/(name+'-weights.npz')) as w:
        net=BASE.encoder.Code(w['idf'])
        net.load_state_dict({k:torch.from_numpy(z) for k,z in w.items()})
        net.eval().requires_grad_(False)
        table=w['table'][nouns].astype('f8')
        projection=table@w['linear'].astype('f8').T
    x=np.stack([net.emit(part) for part in np.split(neutral,2)]).reshape(-1,512)
    code=BASE.packet.write_scores(x)
    with np.load(p[326]/(name+'.npz')) as old,np.load(p[330]/(name+'.npz')) as fresh:
        np.testing.assert_array_equal(code[:768],fresh['wire'][1])
        np.testing.assert_array_equal(code[768:],old['wire16'][1].reshape(-1,18))
    binary=lambda z:BASE.packet.binary(BASE.packet.read(z))
    alone=net.emit(np.repeat(nouns[:,None],16,1))
    projection-=projection.mean(1,keepdims=True)
    projection*=np.sqrt(512)/np.linalg.norm(projection,axis=1,keepdims=True)
    np.testing.assert_allclose(alone,projection,rtol=2e-5,atol=1e-5)
    return {'Context':tree.unit(binary(code)[idx].mean(1,dtype='f8')),
            'ContextRaw':tree.unit(x[idx].mean(1,dtype='f8')),
            'Isolated':tree.unit(binary(BASE.packet.write_scores(alone)).astype('f8')),
            'IsolatedRaw':tree.unit(alone.astype('f8')),'Table':tree.unit(table)}


def verdict(rate,gain,accuracy,small,breadth,q99):
    good=rate>=.35 and gain>=.05-1e-12 and accuracy>=.375 and small>=.25 and breadth>=6
    return 'negative' if not good else 'success' if rate>q99 else 'inconclusive'


def controls():
    tree.controls()
    args=[.35,.05,.375,.25,6,.25]
    assert verdict(*args)=='success'
    for i in range(6):
        g=args.copy()
        g[i]+=-.01 if i!=5 else .1
        assert verdict(*g)==('negative' if i<5 else 'inconclusive')


def main(mode,out,root):
    out.mkdir(exist_ok=True,parents=True)
    c,v=prior.inputs(root)
    prev=root/'exp_00350/001_grouping'
    assert digest(prev/'verified.json')==PIN
    ref=load(prev/'verified.json')
    assert ref==load(prev/'scores.json') and ref['setup']==digest(prev/'setup.json')
    conf=load(prev/'setup.json')
    assert conf.pop('observations') and conf==c
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    cfg=dict(f350=PIN,code={k:digest(prior.HERE/(k+'.py')) for k in FILES},
             spec_sha256=digest(SPEC),terms=c['terms'])
    rng=np.random.default_rng(3501)
    order=rng.permutation(64)
    y=np.concatenate([np.tile(np.arange(32)//4,2)[None,:],
           np.concatenate([rng.permuted(np.tile(np.arange(32)//4,(5000,1)),axis=1) for _ in range(2)],1)])
    p=BASE.paths(root)
    ids,neutral,ix,nouns=panel(p)
    candidates={k:cases(p,k,neutral,ix,nouns) for k in v}
    candidates['Bag']=dict(Context=literal(neutral,ix),Natural=literal(ids,ix))
    assert all(len(np.unique(a,axis=0))>=32 for row in candidates.values() for a in row.values())
    path=out/'setup.json'
    if mode=='preflight':
        controls()
        for name in ('Binary-Matched','Binary-Natural'):
            expected=ref['views']['Adjacent'][name]
            assert tree.view(v['Adjacent'][name],order,y)[0]==expected
        cfg['observations']=observations(SPEC,{k:(0,m) for k,m in dict(
           source=5,occurrences=1536,primary=2,projection=192,edits=4608,gates=6).items()})
        return write(path,cfg)
    locked=load(path)
    assert locked.pop('observations') and locked==cfg
    raw,views={},{}
    for name,items in candidates.items():
        views[name]={}
        for k,x in items.items():
            row,packet=tree.view(x,order,y)
            key=name+'-'+k
            raw[key]=store(out,key,packet,mode=='verify')[0]
            views[name][k]=row
            print(key,round(row['purity'],4),round(row['hit'],4))
    a=views['Adjacent']['Context']
    gain=a['purity']-max(views[k]['Context']['purity'] for k in ('Initial','Rotated'))
    result=verdict(a['purity'],gain,a['hit'],min(a['by_bank']),sum(x>.125 for x in a['by_group']),a['q99'])
    s=dict(setup=digest(path),raw=raw,views=views,decision=result,
           bag_gain=a['purity']-views['Bag']['Context']['purity'])
    print(result,s['bag_gain'])
    if mode=='verify':assert s==load(out/'scores.json')
    write(out/('verified.json' if mode=='verify' else 'scores.json'),s)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
