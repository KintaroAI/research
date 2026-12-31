"""F580. Scalar trust calibration with a protected quarter of recent probability."""
import numpy as np
from recsa_utility_model import issued

MODES = ('Original','Constant','Offset','Calibrated')
SLOPES = np.arange(51)/20.
OFFSETS = np.arange(-50,51)/10.


def logit(p):
    z = np.clip(p/.75,1.e-12,1-1.e-12)
    return np.log(z)-np.log1p(-z)


def calibrate(p,a,b):
    if (a,b)==(1.,0.):
        return p.copy()
    return .75/(1.+np.exp(-(a*logit(p)+b)))


def sequential(p,views):
    w = np.column_stack((1-p,p,np.zeros(len(p))))
    return issued(w,views[:,[0,1,1]])


def sequence(views):
    bits = views.sum(2).T
    minimum = bits.min(0)
    likelihood = np.exp2(minimum-bits)
    assert np.isfinite(likelihood).all() and (likelihood>0).all()
    return minimum,*likelihood


def total(p,base,r,o):
    return base-np.log2(r*(1.-p)+o*p)


def fit(p,views):
    assert views.shape==(len(p),2,32)
    base,r,o = sequence(views)
    z = logit(p)
    scores = np.zeros((len(SLOPES),len(OFFSETS)))
    for i,a in enumerate(SLOPES):
        mass = .75/(1.+np.exp(-(a*z[None,:]+OFFSETS[:,None])))
        if a==1:
            mass[OFFSETS==0] = p
        scores[i] = total(mass,base,r,o).mean(1)/32
    assert np.isfinite(scores).all()
    # Row-major argmin implements slope then intercept tie order.
    picks = dict(Original=(20,50),Constant=(0,scores[0].argmin()),
                 Offset=(20,scores[20].argmin()),Calibrated=np.unravel_index(scores.argmin(),scores.shape))
    models = {}
    for name,(i,j) in picks.items():
        a,b = SLOPES[i],OFFSETS[j]
        m = calibrate(p,a,b)
        nll = sequential(m,views).mean()
        np.testing.assert_allclose(nll,scores[i,j],rtol=0,atol=2.e-11)
        models[name] = dict(slope=float(a),intercept=float(b),bits=float(scores[i,j]),
                            mean=float(m.mean()))
    return scores,models
