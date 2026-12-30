"""F434. Infer a change of coordinates from embeddings without text examples."""
import numpy as np

from keymap_probe import solve, apply

BUDGETS = {'Ridge': (32,128,256,512,1024,2048,10000),
           'Orthogonal': (512,1024,2048,10000)}


def unit(x):
    norm = np.linalg.norm(x,axis=1,keepdims=True)
    assert np.isfinite(norm).all() and np.all(norm>0)
    return x/norm


def describe(table):
    """Label-free descriptor based on the two tails of each cosine distribution."""
    m = len(table)-1
    ranks = np.unique(np.rint(np.geomspace(1,(m+1)//2,num=64)).astype(int))
    x = unit(table-table.mean(0))
    similarities = x@x.T
    np.fill_diagonal(similarities,np.inf)
    similarities.sort(axis=1)
    # Exclude the infinite diagonal at index m.
    features = similarities[:,np.r_[ranks-1,m-ranks]]
    return unit((features-features.mean(0))/features.std(0))


def reciprocal(x,y):
    m = x@y.T
    j = np.argmax(m,axis=1)
    i = np.flatnonzero(m.T.argmax(1)[j]==np.arange(len(x)))
    return i,j[i]


def unpaired(x,y):
    """Return all five fits. The arrays have unrelated row order."""
    unit_y = unit(y)
    history = []
    for k in range(5):
        if k==0:
            i,j = reciprocal(describe(x),describe(y))
        else:
            i,j = reciprocal(unit(apply(x,history[-1][2])),unit_y)
        assert len(i)>=x.shape[1]+1
        w = solve('Orthogonal',x[i],y[j])
        history.append((i,j,w))
    return history


def dictionary(source,recipient):
    for kind,counts in BUDGETS.items():
        for n in counts:
            yield kind+str(n),solve(kind,source[:n],recipient[:n])
    yield 'Wrong',solve('Wrong',source[:2048],recipient[:2048])


def plan():
    ids,src,tgt = [np.random.default_rng(seed).permutation(10000)
                   for seed in (4341,4342,4343)]
    assert np.unique(ids).size==10000 and (src!=tgt).sum()>9900
    return ids,src,tgt


def rank(q,candidates,truth):
    """Cosine ranks with ties settled by the first candidate row."""
    x,y = unit(q),unit(candidates)
    win = np.empty(len(x),dtype=np.int32)
    r = np.empty_like(win)
    for a in range(0,len(x),384):
        z = slice(a,a+384)
        dots = x[z]@y.T
        win[z] = dots.argmax(1)
        score = np.take_along_axis(dots,truth[z,None],1)
        ties = (dots==score)&(np.arange(len(y))[None,:]<truth[z,None])
        r[z] = 1 + (dots>score).sum(1) + ties.sum(1)
    assert np.array_equal(r==1,win==truth) and r.min()>=1 and r.max()<=len(y)
    return dict(winner=win,rank=r)


def isometry():
    rng = np.random.default_rng(4344)
    source = rng.normal(size=(1024,256))
    rot,_ = np.linalg.qr(rng.normal(size=(256,256)))
    idx = rng.permutation(1024)
    target = (source@rot + rng.normal(size=256)*.05)[idx]
    truth = np.argsort(idx)
    a = unpaired(source,target)
    wrong = solve('Wrong',source,target[truth])
    for _,_,mat in a:
        assert (rank(apply(source,mat),target,truth)['rank']==1).mean()>=.99
    assert (rank(apply(source,wrong),target,truth)['rank']==1).mean()<.1
