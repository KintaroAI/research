"""Preserve a fraction of every baseline probability while reading earlier evidence."""
import numpy as np

BUDGETS = (.01,.02,.05,.10,.25,.50,1.)
METHODS = ('Fixed','Tight','Floor')
TOL = 2.e-11


def probability(logits):
    z = np.asarray(logits,dtype='f8')
    assert z.ndim==2 and np.isfinite(z).all()
    p = np.exp(z-z.max(1,keepdims=True))
    return p/p.sum(1,keepdims=True)


def factors(a,r,budgets=BUDGETS):
    """Return a scalar per row and method, with no labels or panel information."""
    assert a.shape==r.shape and a.ndim==2
    for v in (a,r):
        assert np.isfinite(v).all() and (v>0).all()
        assert np.abs(v.sum(1)-1.).max()<TOL
    ratio = r/a
    # Ordered by decreasing R/A, all free coordinates form a prefix.
    # For any prefix S, c R(S)+t(1-A(S)) <= 1. The actual free
    # prefix attains equality, so choose the smallest such upper bound.
    order = np.argsort(-ratio,axis=1,kind='stable')
    ca = np.take_along_axis(a,order,axis=1).cumsum(1)
    cr = np.take_along_axis(r,order,axis=1).cumsum(1)
    cheapest = ratio.min(1)
    result = {}
    for b in budgets:
        assert np.isfinite(b) and b>0
        t = 2.**(-b)
        f = (1.-t)*np.ones(len(a))
        tight = f/np.maximum(f,1.-cheapest)
        floor = np.where(cheapest>=t,1.,np.min((1.-t+t*ca)/cr,axis=1))
        assert (floor>0).all() and (floor<=1.+TOL).all()
        result[b] = dict(Fixed=f,Tight=tight,Floor=np.minimum(floor,1.))
    return result


def apply(a,r,method,b,scale):
    c = np.asarray(scale)[:,None]
    t = 2.**(-b)
    if method=='Floor':
        return np.maximum(t*a,c*r)
    if method in ('Fixed','Tight'):
        return (1.-c)*a+c*r
    raise ValueError(method)


def diagnostics(a,q):
    assert np.isfinite(q).all() and (q>0).all()
    return np.abs(q.sum(1)-1.),-np.log2((q/a).min(1))


def validate(a,q,b):
    error,loss = diagnostics(a,q)
    assert error.max()<=TOL and loss.max()<=b+TOL
    return error,loss
