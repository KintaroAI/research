"""Literal checks for F541's forecast constraints and measurement rules."""
import numpy as np
from recsa_protect import BUDGETS,METHODS,TOL,apply,factors,probability,validate
from recsa_floor import decision,interval,raw


def project(a,r,b):
    return apply(a,r,'Floor',b,factors(a,r,[b])[b]['Floor'])


def allocation():
    a = np.array([[.25,.75],[.75,.25],[.5,.5]])
    r = np.array([[.99,.01],[.02,.98],[.5,.5]])
    np.testing.assert_allclose(project(a,r,1.),[[.625,.375],[.375,.625],[.5,.5]],atol=TOL)
    np.testing.assert_array_equal(project(a,a,.05),a)
    good = np.array([[.24,.76],[.65,.35],[.6,.4]])
    np.testing.assert_array_equal(project(a,good,1.),good)
    damaged = False
    try:
        validate(a,r,.05)
    except AssertionError:
        damaged = True
    assert damaged
    u = np.array([[.5,.25,.25]])
    v = np.array([[.125,.25,.625]])
    grid = np.linspace(0.,1.,1401)
    total = np.maximum(.5*u,grid[:,None]*v).sum(1)
    expected, = np.flatnonzero(np.abs(total-1.)<1.e-12)
    np.testing.assert_allclose(project(u,v,1.),np.maximum(.5*u,grid[expected]*v),atol=TOL)


def coverage():
    rng = np.random.default_rng(5412)
    a = probability(rng.normal(size=(4,10000)))
    r = probability(rng.normal(size=(4,10000))*3.)
    ix = rng.permutation(10000)
    c = factors(a,r)
    other = factors(a[:,ix],r[:,ix])
    for b in BUDGETS:
        for method in METHODS:
            compare = c[b][method]
            q = apply(a,r,method,b,compare)
            validate(a,q,b)
            np.testing.assert_allclose(compare,other[b][method],rtol=0.,atol=TOL)
            np.testing.assert_array_equal(compare[:1],factors(a[:1],r[:1],[b])[b][method])
            assert np.all(c[b]['Fixed']<=c[b]['Tight']+TOL)
    assert (np.diff(np.stack([c[b]['Floor'] for b in BUDGETS]),axis=0)>=-TOL).all()


def thresholds():
    status = decision([.5,.1,.8],[0,.5,1.],1.,{'A':[.1,.02,.3]})
    assert set(status.values())=={'success'}
    status = decision([.499,.1,.8],[0,.4,1.],1.,{'A':[.09,.02,.3]})
    assert status['retention']==status['allocation']=='negative'
    status = decision([.51,0.,.8],[.1,.5,.9],1.,{'A':[.1,0.,.2]})
    assert status['retention']==status['allocation']=='inconclusive'
    assert decision([.6,.1,.9],[.3,-.001,.8],1.,{'A':[.1,.01,.2]})['retention']=='negative'
    assert interval(np.repeat([-1.,0.,1.],128))==[0.]*3
    y = np.repeat(np.arange(48),8)
    assert interval(y)==interval(y[::8])
    a = np.full((2,2),.5)
    assert not raw(a,a,np.arange(2))['first'].any()


def checks():
    allocation()
    coverage()
    thresholds()
    return 9


if __name__=='__main__':
    print('F541 literal probability and score fixtures',checks())
