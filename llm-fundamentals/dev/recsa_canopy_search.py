"""F540. Write parent vectors once. Keep the original layout and leaf scoring."""
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from recsa_chain_index import search,unit,WIDE,WIDTH
from recsa_canopy_model import upward

WIDTHS=dict(Small=(16,)*14,Medium=(32,)*14,Normal=WIDTH,Wide=WIDE)
COST=dict(Small=398,Medium=734,Normal=1342,Wide=2684)
eq=np.testing.assert_array_equal


@torch.no_grad()
def internal(keys,layout,original,arm,model):
    x=torch.tensor(unit(keys)[layout.ravel()],dtype=torch.float32)
    nodes=original.copy()
    stats=[]
    for y in upward(x,arm,model):
        n=len(y)
        lengths=y.norm(dim=-1)
        assert torch.isfinite(y).all() and lengths.min()>1e-7 and lengths.max()<1e4
        stats.append([n,float(lengths.min()),float(lengths.mean()),float(lengths.max())])
        nodes[n-2:2*n-2]=F.normalize(y,dim=1).half().numpy()
    assert len(stats)==13
    eq(nodes[16382:],original[16382:])
    return nodes,np.array(stats)


def swap(nodes):
    copied=nodes.copy()
    copied[:16382]=nodes[:16382].reshape(-1,2,128)[:,::-1].reshape(-1,128)
    return copied


def edges(ref,b):
    return ref[str(b)+'_Fold_layout'],ref[str(b)+'_Fold_nodes']


def replay(z,orig,b):
    rows,nodes=edges(orig,b)
    top,leaves,_,path=search((rows,nodes),z['key'],unit(z['v']),WIDE,True)
    eq(top,orig[str(b)+'_Fold_top'])
    eq(leaves,orig[str(b)+'_Fold_leaves'])
    assert path.shape[1]+leaves.shape[1]==2684
    assert rows.shape==(16384,3) and nodes.shape==(32766,128)


def exhaustive(q,keys):
    out=[]
    x=keys.astype('d')
    for i in range(0,len(q),128):
        dot=q[i:i+128]@x.T
        out.append(dot.argmax(1))
    return np.concatenate(out)


def route(z,orig,b,models):
    layout,reference=edges(orig,b)
    q,k=unit(z['v']),z['key']
    vals={'Mean':reference}
    r={}
    for arm,net in models.items():
        stamp=perf_counter()
        vals[arm],r[arm+'_norm']=internal(k,layout,reference,arm,net)
        r[arm+'_nodes']=vals[arm]
        print('Written',arm,'bank',b,'seconds',perf_counter()-stamp,flush=True)
    vals['Damaged']=swap(vals['Recursive'])
    for arm,nodes in vals.items():
        for s,width in WIDTHS.items():
            if arm=='Damaged' and s!='Normal':
                continue
            name=arm+s
            top,leaves,_,trace=search((layout,nodes),k,q,width,True)
            assert trace.shape[1]+leaves.shape[1]==COST[s]
            r[name+'_top']=top
            r[name+'_leaves']=leaves
            if arm=='Mean' and s=='Wide':
                eq(top,orig[str(b)+'_Fold_top'])
            print('Bank',b,name,'scored',COST[s],flush=True)
    r['scan']=exhaustive(q,k)
    return r


def decision(changes,thresholds):
    if any(row[0]<lim for row,lim in zip(changes,thresholds,strict=True)):
        return 'negative'
    return 'success' if all(row[1]>0 for row in changes) else 'inconclusive'


def half(delta):
    if delta[0]<-30:
        return 'negative'
    return 'success' if delta[1]>=-30 else 'inconclusive'


def statistics(results):
    names=[k[:-4] for k in results[0] if k.endswith('_top')]
    vectors={name:np.empty((3072,4),bool) for name in names}
    scan=np.empty(3072,bool)
    for r in results:
        keep=r['source']>=0
        i=r['ids'][keep]
        truth=r['source'][keep,None]
        oracle=r['scan'][keep,None]
        scan[i]=truth[:,0]==oracle[:,0]
        for name in names:
            seen=r[name+'_leaves'][keep]
            top=r[name+'_top'][keep]
            vectors[name][i]=np.c_[(truth==seen).any(1),(truth==top).any(1),truth[:,0]==top[:,0],
                                    (seen==oracle).any(1)]
    rng=np.random.default_rng(5382)
    draw=rng.integers(1536,size=(5000,3072),dtype='i4')
    draw[:,1536:]+=1536
    def effect(a,b,j):
        d=vectors[a][:,j].astype('i2')-vectors[b][:,j]
        return [int(d.sum()),*np.percentile(d[draw].sum(1),(2.5,97.5)).tolist(),
                int((d>0).sum()),int((d<0).sum())]
    summary={k:v.sum(0).tolist() for k,v in vectors.items()}
    checks={}
    for name in ('LocalNormal','RecursiveNormal'):
        delta=[effect(name,'MeanNormal',j) for j in [0,2]]
        narrow=effect(name,'MeanWide',2)
        checks[name]=dict(reach=delta[0],first=delta[1],half=narrow,decision=decision(delta,[60,30]),
                          noninferior=half(narrow))
    direct=effect('RecursiveNormal','LocalNormal',2)
    return dict(results=summary,checks=checks,relative=direct,prefer=bool(direct[1]>0),
                decision=checks['RecursiveNormal']['decision'],scan=int(scan.sum()),costs=COST)
