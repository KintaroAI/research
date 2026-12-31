"""F538 independent replay of stored-graph searches and story-level comparisons."""
from pathlib import Path
from hashlib import sha256
import sys
import numpy as np
from subword_common import digest,load,HERE

eq=np.testing.assert_array_equal


def unit(k):
    return k.astype('d')/np.sqrt(np.square(k.astype('d')).sum(-1,keepdims=True))


def trace(tree,leaves,query,wide=False,fold=False):
    ids,summary=tree
    eq(np.sort(ids.ravel()),np.arange(len(leaves)))
    rep=leaves if fold else unit(leaves)
    active=np.zeros((len(query),1),dtype='i4')
    walk=[]
    for h,keep in enumerate([(145 if wide else 64)]*12+([146,144] if wide else [64,64]),1):
        children=np.empty((len(query),active.shape[1]*2),dtype='i4')
        children[:,0::2]=active*2
        children[:,1::2]=active*2+1
        at=children+2**h
        walk.append(at)
        def price(v,where):
            return np.concatenate([np.einsum('ij,ikj->ik',query[l:l+40],v[where[l:l+40]])
                                   for l in range(0,len(query),40)])
        score=price(summary,at-2)
        chosen=np.argsort(-score,axis=1,kind='stable')[:,:keep]
        active=children[np.arange(len(query))[:,None],chosen]
    reached=ids[active].reshape(len(query),-1)
    costs=price(rep,reached)
    return np.column_stack(walk),reached,costs


def check_path(r,name,pieces):
    walk,leaves,score=pieces
    def fp(z):
        return sha256(np.ascontiguousarray(z)).hexdigest()
    eq([fp(walk),fp(score)],r[name+'_trace'])
    eq(leaves,r[name+'_leaves'])
    eq([walk.shape[1],leaves.shape[1]],r[name+'_cost'])
    assert walk.shape[1]+leaves.shape[1]==(2684 if name in ('Wide','Parallel','Fold') else 1342)
    order=np.lexsort((leaves,-score),axis=1)
    ranked=np.take_along_axis(leaves,order,1)
    top=np.array([list(dict.fromkeys(row))[:8] for row in ranked])
    eq(top,r[name+'_top'])
    return top


def replay(b,p,r,data):
    with np.load(p/f'b{b}-keys.npz') as f:
        anchor,earlier,fold,query=[f[k] for k in ('anchor','earlier','key','v')]
    q=unit(query)
    perm=np.random.default_rng(5381+b).permutation(49152)
    eq(perm,r['perm'])
    lookup=np.full(50688,-1)
    lookup[data['bank'][b]]=np.arange(49152)
    eq(data['ask'][b],r['ids'])
    y=lookup[r['ids']]
    eq(y,r['source'])
    def tree(name):
        return r[name+'_layout'],r[name+'_nodes']
    part=trace(tree('A'),earlier,q)
    alt=trace(tree('Alternate'),earlier,q)
    check_path(r,'Half',part)
    check_path(r,'Second',alt)
    check_path(r,'Parallel',tuple(np.column_stack(pair) for pair in zip(part,alt)))
    check_path(r,'Wide',trace(tree('A'),earlier,q,True))
    check_path(r,'Fold',trace(tree('Fold'),fold,q,True,True))
    b1=check_path(r,'Anchor',trace(tree('B'),anchor[perm],q))
    eq(perm[b1],r['Pointer_top'])
    eq(perm[r['Anchor_leaves']],r['Pointer_leaves'])
    eq(r['Pointer_cost'],r['Anchor_cost'])
    top=b1[:,0]
    k=unit(anchor[perm[top]])
    damaged=unit(anchor[perm[(top+24576)%49152]])
    kept=y>=0
    for name,query in [('Only',k),('Chain',unit(q+.5*k)),('Broken',unit(q+.5*damaged)),
                       ('Supplied',unit(q[kept]+.5*unit(anchor[y[kept]])))]:
        check_path(r,name,trace(tree('A'),earlier,query))
    print('Verified all paths in bank',b,flush=True)


def main(out,data):
    setup=load(out/'setup.json')
    res=load(out/'verified.json')
    assert digest(out/'setup.json')==res['setup'] and digest(out/'outputs.npz')==res['raw']
    assert res==load(out/'scores.json')
    for m,sha in setup['code'].items():
        assert digest(HERE/(m+'.py'))==sha
    spec=HERE.parent/'tasks/00526-recsa-chain.json'
    assert digest(spec)==setup['spec_sha256'] and digest(spec.with_suffix('.md'))==load(spec)['plan_sha256']
    source=data/'exp_00478/001_lexbank'
    assert digest(source/'verified.json')==setup['source']
    with np.load(source/'sources.npz') as f:
        info=dict(f)
    table={arm:np.zeros((3072,4),int) for arm in res['results']}
    count=np.zeros(3072)
    for b in range(2):
        with np.load(out/'outputs.npz') as f:
            r={k[2:]:f[k] for k in f.files if k.startswith(f'{b}_')}
        replay(b,source,r,info)
        keep=r['source']>=0
        i=r['ids'][keep]
        count[i]+=1
        target=r['source'][keep,None]
        for arm,t in table.items():
            ix=slice(None) if arm=='Supplied' else keep
            a=r[arm+'_top'][ix]
            t[i,0]=a[:,0]==target[:,0]
            t[i,1]=(a==target).any(1)
            t[i,2]=(r[arm+'_leaves'][ix]==target).any(1)
            t[i,3]=a[:,0]
    eq(count,np.ones(3072))
    anchors=table['Pointer'][:,0].astype(bool)
    ref=table['Half']
    for arm,t in table.items():
        a=t[:,0]
        row=dict(hit=a.sum(),eight=t[:,1].sum(),reach=t[:,2].sum(),same=(t[:,3]==ref[:,3]).sum(),
                 when_correct=a[anchors].sum(),when_wrong=a[~anchors].sum(),
                 gains=(a>ref[:,0]).sum(),loss=(a<ref[:,0]).sum())
        assert row==res['results'][arm]
    boot=np.random.default_rng(5382).integers(1536,size=(5000,3072),dtype=np.int32)
    boot[:,1536:]+=1536
    for arm,deal in [('Chain','decision'),('Fold','chronology')]:
        status='success'
        for other,expected in res['comparisons'][arm].items():
            d=table[arm][:,0]-table[other][:,0]
            bounds=np.quantile(d[boot].sum(1),(.025,.975))
            eq(expected,[d.sum(),*bounds,(d>0).sum(),(d<0).sum()])
            if d.sum()<60:
                status='negative'
            elif bounds[0]<=0 and status=='success':
                status='inconclusive'
        assert res[deal]==status
    print('F538 verified paired source memberships, counts and decisions.')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
