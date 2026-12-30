"""F336. Decode the dictionary and replay every visit from the archived partitions."""
from pathlib import Path
import sys

import numpy as np

from audit257 import digest,load

KINDS=('Order','Shuffle','Grouped','Miswired')
METHODS=KINDS+('SameCost','SameLeaves')
BEAMS=(1,2,4,8,16,32,64,128)
# Includes only internal scores. Each surviving terminal node adds three leaf scores.
VISITED=(14,26,46,78,126,190,254,254)
GEN=np.random.default_rng(3101)
DRAWS=np.column_stack([GEN.choice(np.arange(i,48,2),size=(5000,24)) for i in (0,1)])


def close(a,b):
    np.testing.assert_allclose(a,b,atol=1e-12,rtol=0,equal_nan=False)


def sources(root,meta):
    earlier={}
    paths={}
    for n,slug in [(286,'keyrate'),(328,'fresh'),(331,'neighborhood')]:
        p=paths[n]=root/f'exp_{n:05d}'/('001_'+slug)
        assert digest(p/'verified.json')==meta['f'+str(n)]
        earlier[n]=load(p/'verified.json')
        assert digest(p/'setup.json')==earlier[n]['setup']
    f=load(paths[328]/'setup.json')
    assert not any(x['hits'] for x in f['history'][-1]['training'].values())
    assert digest(paths[328]/'panel.npz')==f['panel']
    panel=dict(np.load(paths[328]/'panel.npz'))
    pos=panel['pos'].ravel()
    words=panel['ids'].reshape(768,16)[np.arange(768),pos]
    lookup=panel['markers'].ravel().tolist()
    assert len(set(lookup))==32
    labels=np.array([lookup.index(w) for w in words])
    np.testing.assert_array_equal(labels%4,panel['word'].ravel())
    np.testing.assert_array_equal(labels//4,np.arange(768)%8)
    index=sorted(range(768),key=lambda i:(panel['shard'].flat[i],panel['row'].flat[i]))
    sides=[np.array([i for i in index if pos[i]==k]) for k in (4,11)]
    assert all(len(x)==384 and np.all(np.bincount(labels[x])==12) for x in sides)
    for key in ('messages','traces'):
        assert digest(paths[331]/(key+'.npz'))==earlier[331][key]
    with np.load(paths[331]/'messages.npz') as z:
        packet=z['Fit'][:768]
    with np.load(paths[331]/'traces.npz') as z:
        truth=z['Fit'][0,1]
    name='Synopsis-Fit384-dict.f16'
    assert digest(paths[286]/name)==earlier[286]['raw'][name]
    book=np.fromfile(paths[286]/name,dtype='<f2').reshape(32,4096,16)
    assert packet.dtype==np.uint8 and packet.shape==(768,48) and np.isfinite(book).all()
    x=np.empty((768,512))
    for row,buf in enumerate(packet):
        code=int.from_bytes(buf,'little')
        x[row]=np.concatenate([field[(code>>(12*j))&4095] for j,field in enumerate(book)])
    x/=np.sqrt(np.sum(x*x,axis=1))[:,None]
    assert np.isfinite(x).all()
    return x,labels,sides,truth


def clustered(x,ids):
    """Regenerate both children with a stable median split at each refinement."""
    a=np.sort(ids)
    v=x[a]
    first=v[np.argmin(v@np.mean(v,axis=0))]
    second=v[np.argmin(v@first)]
    for step in range(5):
        delta=v@(second-first)
        order=np.lexsort((a,delta))
        mid=len(a)//2
        if step<4:
            means=np.array([v[order[:mid]].mean(0),v[order[mid:]].mean(0)])
            norms=np.linalg.norm(means,axis=1)
            first,second=means/np.maximum(norms[:,None],1e-300)
    if len(a)==6:
        return a[order]
    return np.r_[clustered(x,a[order[:mid]]),clustered(x,a[order[mid:]])]


def check_tree(x,kind,j,grouped,leaves,nodes):
    assert leaves.shape==(128,3) and np.issubdtype(leaves.dtype,np.integer)
    assert nodes.shape==(254,512) and nodes.dtype==np.float16 and np.isfinite(nodes).all()
    expected=np.arange(384)
    if kind=='Shuffle':
        expected=np.random.default_rng(3361+j).permutation(384)
    if kind in ('Grouped','Miswired'):
        expected=grouped
    np.testing.assert_array_equal(leaves.ravel(),expected)
    np.testing.assert_array_equal(np.sort(leaves.ravel()),np.arange(384))
    if kind=='Miswired':
        x=x[np.random.default_rng(3363+j).permutation(384)]
    # Rebuild unnormalized sums bottom-up, including all three distinct leaves.
    collected=x[leaves].sum(1)
    for height in range(7,0,-1):
        n=2**height
        length=np.linalg.norm(collected,axis=1)
        normalized=collected/np.where(length>0,length,1)[:,None]
        np.testing.assert_array_equal(nodes[n-2:2*n-2],normalized.astype('<f2'))
        collected=collected[::2]+collected[1::2]


def descend(query,bank,leaves,nodes,trace):
    # The audit may inspect every score. Reconstruct which nodes were actually read.
    all_scores=np.einsum('qd,nd->qn',query,nodes)
    assert np.isfinite(all_scores).all()
    paths={}
    for b,n in zip(BEAMS,VISITED,strict=True):
        keep=np.ones((384,1),dtype=int)
        levels=[]
        for depth in range(1,8):
            candidates=np.repeat(keep*2,2,axis=1)
            candidates[:,1::2]+=1
            assert np.all((candidates>=2**depth)&(candidates<2**(depth+1)))
            levels.append(candidates)
            scores=all_scores[np.arange(384)[:,None],candidates-2]
            # Stable ties follow the visit order of their parent nodes.
            selected=np.argsort(-scores,axis=1,kind='stable')[:,:b]
            keep=candidates[np.arange(384)[:,None],selected]
        visits=np.column_stack(levels)
        assert visits.shape==(384,n) and np.all(np.diff(np.sort(visits,axis=1))>0)
        np.testing.assert_array_equal(trace[f'visits{b}'],visits)
        paths[b]=leaves[keep-128].reshape(384,3*b)
    return paths


def weights(scores,eligible):
    """Fractional top ten. Fewer eligible records leave the missing slots empty."""
    assert np.isfinite(scores).all()
    ordered=np.sort(np.where(eligible,scores,-np.inf),axis=1)[:,::-1]
    if scores.shape[1]<10:
        return eligible.astype(float)
    cutoff=ordered[:,9,None]
    complete=np.isfinite(cutoff)
    threshold=np.where(complete,cutoff,0.)
    wins=eligible&(scores>threshold+1e-9)
    ties=eligible&(np.abs(scores-threshold)<=1e-9)
    fraction=(10-wins.sum(1)) / np.maximum(1,ties.sum(1))
    votes=np.where(complete,wins+ties*fraction[:,None],eligible.astype(float))
    close(votes.sum(1),np.minimum(eligible.sum(1),10))
    return votes


def stats(rows,target):
    means=rows.reshape(48,16).mean(1)
    close(means,target['episodes'])
    close(rows.mean(),target['estimate'])
    ci=np.percentile(means[DRAWS].mean(1),[2.5,97.5])
    close(ci,target['ci95'])
    if 'groups' in target:
        close(rows.reshape(96,8).mean(0),target['groups'])
    return rows.mean(),ci[0]


def verdict(rows,truth,report):
    recall,precision=rows['Grouped'].T
    chance=36/372
    gaps=dict(half=recall-.5,gain=(precision-chance)-.85*(truth-chance))
    for name in ('Order','Miswired','SameCost'):
        gaps[name]=recall-rows[name][:,0]
    assert set(gaps)==set(report['gaps'])
    outcomes=[]
    for name,values in gaps.items():
        pair=np.array(stats(values,report['gaps'][name]))
        outcomes.append(pair>=-1e-12 if name in ('half','gain') else pair>0)
    point,lower=np.all(outcomes,axis=0)
    result='negative' if not point else ('success' if lower else 'inconclusive')
    assert result==report['decision']
    return result


def main(out,root):
    cfg,report=load(out/'setup.json'),load(out/'verified.json')
    assert report==load(out/'scores.json') and report['setup']==digest(out/'setup.json')
    for name,h in cfg['code'].items():
        assert digest(Path(__file__).with_name(name+'.py'))==h
    x,labels,sides,truth=sources(root,cfg)
    close(truth.mean(),report['flat'])
    rng=np.random.default_rng(3365)
    rows={b:{name:np.full((768,2),np.nan) for name in METHODS} for b in BEAMS}
    qindex=np.arange(384)[:,None]
    for j,dst in enumerate(sides):
        src=sides[1-j]
        query,bank=x[src],x[dst]
        different=labels[src,None]!=labels[dst]
        related=different&((labels[src,None]//4)==(labels[dst]//4))
        assert np.all(different.sum(1)==372) and np.all(related.sum(1)==36)
        close((weights(related.astype(float),different)*related).sum(1)/10,np.ones(384))
        close((weights(np.zeros((384,384)),different)*related).sum(1)/10,np.full(384,36/372))
        assert not weights(np.ones((1,12)),np.zeros((1,12),bool)).any()
        plain=np.einsum('ik,jk->ij',query,bank)
        flat=weights(plain,different)
        close((flat*related).sum(1)/10,truth[src])
        random=np.stack([rng.permutation(384) for _ in range(384)])
        grouped=clustered(bank,np.arange(384))
        for kind in (*KINDS,'Random'):
            name=kind+str(j)
            path=out/(name+'.npz')
            assert digest(path)==report['raw'][name]
            with np.load(path) as f:
                trace=dict(f)
            np.testing.assert_array_equal(trace['src'],src)
            np.testing.assert_array_equal(trace['dst'],dst)
            if kind!='Random':
                leaves,nodes=trace['leaves'],trace['summary']
                check_tree(bank,kind,j,grouped,leaves,nodes)
                paths=descend(query,bank,leaves,nodes,trace)
            for b,cost in zip(BEAMS,VISITED,strict=True):
                if kind=='Random':
                    candidates={'SameLeaves':random[:,:3*b],'SameCost':random[:,:min(384,3*b+cost)]}
                else:
                    candidates={kind:paths[b]}
                for method,ids in candidates.items():
                    assert np.all(np.diff(np.sort(ids,axis=1))>0)
                    np.testing.assert_array_equal(trace[method+str(b)],ids)
                    sim=plain[qindex,ids]
                    close(sim,trace[method+'sim'+str(b)])
                    got=weights(sim,different[qindex,ids])
                    hit=(got*related[qindex,ids]).sum(1)
                    overlap=np.minimum(got,flat[qindex,ids]).sum(1)
                    rows[b][method][src]=np.column_stack([overlap,hit])/10
                    if b==128:
                        close(got,flat[qindex,ids])
                        close(hit/10,truth[src])
                        close(overlap,np.full(384,10))
        print('F336 recounted all descents and controls in bank',j)
    assert set(report['views'])==set(map(str,BEAMS))
    for b,methods in rows.items():
        for method,values in methods.items():
            assert np.isfinite(values).all()
            for col,metric in enumerate(('recall','precision')):
                stats(values[:,col],report['views'][str(b)][method][metric])
    print('F336 CPU recount passed',verdict(rows[8],truth,report))


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
