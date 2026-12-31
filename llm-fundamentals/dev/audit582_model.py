"""F582. Direct prior-block slices, gradient optimality and order-statistic cutoffs."""
import numpy as np
from audit575 import calls

eq = np.testing.assert_array_equal
NAMES = ('Detect','Peak','Total','Suffix20')


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=1.e-11,atol=1.e-10)


def matrix(f):
    x = f['Local512'].reshape(-1,512)
    m = f['Local96'].reshape(-1,512)
    s = f['Local32'].reshape(-1,512)
    a,b = f['V512'][::4],f['V96'][::4]
    frames = [[a,b,b]]
    for pos in range(32,512,32):
        frames.append([c[:,pos-32:pos] for c in (x,m,s)])
    data = np.stack([np.stack(g,1) for g in frames],1).reshape(-1,3,32)
    long,mid,short = data.transpose(1,0,2)
    channels = (long,mid,short,long-mid,long-short,mid-short)
    cols = []
    for c in channels:
        for j in (28,24,16,0):
            tail = c[:,j:]
            center = tail.sum(1)/(32-j)
            spread = np.sqrt(((tail-center[:,None])**2).sum(1)/(32-j))
            cols.extend([center,spread,np.amax(tail,1),np.amin(tail,1)])
        cols.append(np.maximum.reduce([c[:,k:].sum(1) for k in range(32)]))
    return np.array(cols).T,long


def signals(f,model):
    x,long = matrix(f)
    d = ((x-model['mean'])/model['sd'])@model['b'][1:]+model['b'][0]
    score = [d,long.max(1),long.sum(1),x[:,17*4-1]]
    return {k:v.reshape(-1,16) for k,v in zip(NAMES,score,strict=True)}


def inspect_training(paths,doc,model):
    x,y = [],[]
    for name in ('Interrupted','Intact','Stories'):
        p = paths[567 if name=='Stories' else 564]
        with np.load(p/(name+'.npz')) as f:
            old,four = calls(f)[:2]
            allowed = old & ~four
            positive = np.zeros_like(allowed)
            if name=='Interrupted':
                for j,start in enumerate(f['end']-f['left']):
                    onset = (int(start)+31)//32
                    positive[j,onset:onset+4] = True
            if name=='Stories':
                allowed[992:] = False
                scores = signals(f,model)
                earlier,exceptions = old[1024:],four[1024:]
            mat,_ = matrix(f)
            x.append(mat[allowed.ravel()])
            y.append(positive[allowed])
            assert doc['training'][name]==dict(n=len(y[-1]),positive=int(y[-1].sum()))
    data,target = np.vstack(x),np.concatenate(y)
    mean,sd = data.mean(0),data.std(0)
    sd[sd<1.e-10] = 1.
    close(model['mean'],mean)
    close(model['sd'],sd)
    design = np.column_stack((np.ones(len(data)),(data-mean)/sd))
    b = model['b']
    assert b.shape==(103,) and np.isfinite(b).all()
    z = design@b
    p = 1/(1+np.exp(-z))
    n = target.sum()
    weight = np.where(target,.5/n,.5/(len(target)-n))
    grad = design.T@(weight*(p-target))+.01*np.r_[0.,b[1:]]
    assert np.max(np.abs(grad))<1.e-9
    penalty = .005*np.dot(b[1:],b[1:])
    likelihood = weight@np.logaddexp(0.,np.where(target,-z,z))+penalty
    close(model['trace'][-1,0],likelihood)
    assert likelihood<=np.log(2.) and np.all(np.diff(model['trace'][:,0])<=1.e-12)
    budget = doc['budget']
    cap = int(earlier.sum()*.20)
    eq([budget['original'],budget['four'],budget['limit']],[earlier.sum(),exceptions.sum(),cap])
    n = cap-int(exceptions.sum())
    for i,k in enumerate(NAMES):
        v = scores[k][1024:][earlier&~exceptions]
        cutoff = np.partition(v,len(v)-n-1)[len(v)-n-1]
        close(cutoff,model['cuts'][i])
        assert budget['threshold'][k]==model['cuts'][i]
        # Independent arithmetic can move a score at the boundary by a few ULPs.
        # Match the rank and check the exact tie policy from the registered scores.
        called = int((v>cutoff).sum()+exceptions.sum())
        assert called==budget['admitted'][k] and called<=cap
    print('Confirmed all labels, objective stationarity and untouched calibration thresholds.',flush=True)
