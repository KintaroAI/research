"""F538. Follow a content match without access to chronology, then expose time controls."""
import numpy as np
import indexbatch_tree as make
from twotrees_index import descend
from prekey_index import unit
from beam_index import dot
from subword_common import fingerprint

N=49152
WIDTH=(64,)*14
WIDE=(145,)*12+(146,144)
ARMS=('Half','Wide','Parallel','Chain','Only','Broken','Pointer','Fold','Supplied')
eq=np.testing.assert_array_equal


def build(embeddings,bank):
    perm=np.random.default_rng(5381+bank).permutation(N).astype('i4')
    keys={'A':embeddings['earlier'],'B':embeddings['anchor'][perm],'Fold':embeddings['key']}
    trees={k:make.build(v,'cpu',5) for k,v in keys.items()}
    trees['Alternate']=make.build(keys['A'],'cpu',2)
    return keys,trees,perm


def rank(ids,scores):
    order=np.lexsort((ids,-scores),axis=1)
    ordered=np.take_along_axis(ids,order,axis=1)
    new=np.c_[np.ones(len(ids),bool),ordered[:,1:]!=ordered[:,:-1]]
    return ordered[new&(np.cumsum(new,1)<=8)].reshape(len(ids),8)


def search(tree,keys,queries,width,fold=False):
    path,leaves=descend(queries,tree,width)
    vectors=keys if fold else unit(keys)
    values=dot(queries,vectors,leaves)
    top=rank(leaves,values)
    return top,leaves,values,path


def log(raw,arm,trace):
    top,leaves,values,path=trace
    raw[arm+'_top']=top
    raw[arm+'_leaves']=leaves
    raw[arm+'_trace']=np.array([fingerprint(path),fingerprint(values)])
    raw[arm+'_cost']=np.array([path.shape[1],leaves.shape[1]])
    cost=2684 if arm in ('Wide','Fold','Parallel') else 1342
    assert sum(raw[arm+'_cost'])==cost


def revise(q,k,mode):
    if mode=='Only':
        return unit(k)
    return unit(q+.5*unit(k))


def content(a,b,ta,tb,alt,v):
    """Leave the association map and the scoring labels outside this call."""
    out={}
    q=unit(v)
    first=search(ta,a,q,WIDTH)
    second=search(alt,a,q,WIDTH)
    log(out,'Half',first)
    log(out,'Second',second)
    log(out,'Wide',search(ta,a,q,WIDE))
    merged=[np.hstack((x,y)) for x,y in zip(first[1:],second[1:])]
    log(out,'Parallel',(rank(*merged[:2]),*merged))
    near=search(tb,b,q,WIDTH)
    log(out,'Anchor',near)
    j=near[0][:,0]
    for name in ('Chain','Only','Broken'):
        found=b[(j+len(b)//2)%len(b) if name=='Broken' else j]
        new=revise(q,found,name)
        log(out,name,search(ta,a,new,WIDTH))
    return out


def links(out,keys,trees,perm,v):
    log(out,'Fold',search(trees['Fold'],keys['Fold'],unit(v),WIDE,True))
    for tag in ('top','leaves'):
        out['Pointer_'+tag]=perm[out['Anchor_'+tag]]
    out['Pointer_cost']=out['Anchor_cost']


def reference(out,keys,trees,perm,v,y):
    # Never use absent rows to estimate the supplied-direction diagnostic.
    take=np.flatnonzero(y>=0)
    matched=keys['B'][np.argsort(perm)[y[take]]]
    new=revise(unit(v[take]),matched,'Chain')
    log(out,'Supplied',search(trees['A'],keys['A'],new,WIDTH))


def judge(delta):
    if min(row[0] for row in delta.values())<60:
        return 'negative'
    return 'success' if min(row[1] for row in delta.values())>0 else 'inconclusive'


def report(rows):
    result={}
    for name in ARMS:
        flags=[]
        for row in rows:
            y=row['source']
            take=y>=0
            top,vis=[row[name+'_'+field] for field in ('top','leaves')]
            if name!='Supplied':
                top,vis=top[take],vis[take]
            y=y[take,None]
            flags.append(np.column_stack([row['ids'][take],top[:,0]==y[:,0],(top==y).any(1),
                                          (vis==y).any(1),top[:,0]]))
        x=np.vstack(flags)
        x=x[np.argsort(x[:,0])]
        eq(x[:,0],np.arange(3072))
        result[name]=x[:,1:].T
    same=result['Pointer'][0].astype(bool)
    ref=result['Half'][0]
    tables={}
    for name,(winner,short,reached,best) in result.items():
        assert (winner<=short).all() and (short<=reached).all()
        tables[name]=dict(hit=int(winner.sum()),eight=int(short.sum()),reach=int(reached.sum()),
            same=int((best==result['Half'][3]).sum()),when_correct=int(winner[same].sum()),
            when_wrong=int(winner[~same].sum()),gains=int((winner>ref).sum()),loss=int((winner<ref).sum()))
    rng=np.random.default_rng(5382)
    ids=(rng.integers(1536,size=(5000,2,1536),dtype='i4')+np.array([0,1536],dtype='i4')[None,:,None]).reshape(5000,3072)
    def effect(x,y):
        d=(result[x][0]-result[y][0]).astype('i2')
        return [int(d.sum()),*np.percentile(d[ids].sum(1),[2.5,97.5]).tolist(),int((d>0).sum()),int((d<0).sum())]
    change={'Chain':{n:effect('Chain',n) for n in ('Wide','Parallel','Broken')},
            'Fold':{n:effect('Fold',n) for n in ('Wide','Pointer')}}
    return dict(results=tables,comparisons=change,decision=judge(change['Chain']),chronology=judge(change['Fold']))
