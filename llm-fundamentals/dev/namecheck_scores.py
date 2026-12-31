"""F502. Separate retained identities from net count, influence and first-choice changes."""
import numpy as np

from fidelity_scores import compare
from namecheck_panel import ORDER
from namecheck_reader import ALL

SEED = 5021


def draws():
    rng = np.random.default_rng(SEED)
    return np.hstack([rng.integers(i,j,size=(5000,j-i)) for i,j in ((0,32),(32,64),(64,128))])


def interval(x, sample, scale=1.):
    y = np.asarray(x,dtype='f8')*scale
    return [float(y.mean()),*np.percentile(y[sample].mean(1),[2.5,97.5]).tolist()]


def logprobs(z):
    assert np.isfinite(z).all()
    h = z.astype('f8')-z.max(-1,keepdims=True)
    return (h-np.log(np.exp(h).sum(-1,keepdims=True)))/np.log(2.)


def events(saved):
    odds = saved[:,:,0]-saved[:,:,1]
    hit = (odds[:,0] > 0) & (odds[:,1] < 0)
    shift = (odds[:,0]-odds[:,1])/2
    return hit,shift


def measure(z,tgt,dense):
    p = logprobs(z)
    saved = np.take_along_axis(p,tgt[:,None,:],axis=2)
    win,shift = events(saved)
    # Cancel the log normalizer symbolically before checking a strict positive shift.
    logits = np.take_along_axis(z,tgt[:,None,:],axis=2).astype("f8")
    raw_win,delta = events(logits)
    np.testing.assert_array_equal(win,raw_win)
    np.testing.assert_allclose(shift,delta/np.log(2.),atol=1.e-12,rtol=0)
    shift = delta/np.log(2.)
    top = z.argmax(-1).astype('i2')
    right = top == tgt
    kl = (np.exp2(dense)*(dense-p)).sum(-1)
    assert np.isfinite(kl).all() and kl.min() > -1.e-10
    return dict(scores=saved,strict=win,shift=shift,choice=top,correct=right,
                loss=-np.diagonal(saved,axis1=-2,axis2=-1),kl=kl)


def overlap(a,b,idx):
    win,base = a['strict'],b['strict']
    ok,ref = a['correct'],b['correct']
    return dict(kept=int((win & base).sum()), gained=int((win & ~base).sum()),
                lost=int((~win & base).sum()), delta=interval(win*1.-base,idx,len(win)),
                directional=interval(a['shift']-b['shift'],idx),
                top_held=int((ok & ref).sum()), top_gained=int((ok & ~ref).sum()),
                top_lost=int((~ok & ref).sum()), top_changed=int((a['choice'] != b['choice']).sum()),
                top_delta=interval((ok*1.-ref).sum(1),idx,len(win)))


def decision(margin):
    return 'negative' if margin[0]<0 else 'success' if margin[1]>=0 else 'inconclusive'


def describe(a,full,local,idx,eligible):
    strict, shift = a['strict'],a['shift']
    base = full['strict']
    info = dict(wins=int(strict.sum()), positives=int((shift>0).sum()),
                meaningful=int((shift>.1).sum()), median=float(np.median(shift)),
                influence=interval(shift,idx), first=int(a['correct'].sum()),
                both=int(a['correct'].all(1).sum()), kl=float(a['kl'].mean()),
                loss=float(a['loss'].mean()), Full=overlap(a,full,idx), Local=overlap(a,local,idx))
    if eligible:
        for k,metric in [('total',strict),('identity',strict & base)]:
            bound = [v/10 for v in interval(10*metric-9*base,idx,len(base))]
            info[k] = dict(margin=bound,decision=decision(bound))
    return info


def report(events_by_method):
    sample = draws()
    full,local = events_by_method['Full'], events_by_method['Local']
    eligible = bool(full['strict'].sum() >= 64)
    table = {k:describe(a,full,local,sample,eligible) for k,a in events_by_method.items()}
    tests = {}
    if eligible:
        def test(fn):
            # compare takes smaller costs first, including costs in {0,1} for binary events.
            values = {k:fn(events_by_method[k]) for k in ORDER}
            return compare(ORDER,values,sample)[0]
        tests = dict(held=test(lambda a:1.-(a['strict'] & full['strict'])),
                     count=test(lambda a:1.-a['strict']),
                     correct=test(lambda a:1.-a['correct'].mean(1)),
                     changed=test(lambda a:(a['choice'] != full['choice']).mean(1)),
                     kl=test(lambda a:a['kl'].mean(1)))
    return dict(eligible=eligible,table=table,tests=tests,
                decision=tests['held']['decision'] if eligible else 'unqualified')


def outcomes(archive,phase):
    dense = logprobs(archive[phase+'Full'])
    scores = {}
    for k in ALL:
        scores[k] = measure(archive[phase+k],archive['tgt'],dense)
        archive.update({phase+k+'_'+key:v for key,v in scores[k].items()})
    if phase == 'Gap':
        assert not scores['Local']['strict'].any()
        np.testing.assert_array_equal(archive['GapLocal'][:,0],archive['GapLocal'][:,1])
    return report(scores)
