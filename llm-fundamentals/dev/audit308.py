"""F308. Independent recount of the gates, budgets and paired comparisons."""
from itertools import permutations
from pathlib import Path
import sys

import numpy as np

from audit257 import digest, load

IDX = np.array(list(permutations(range(4)))).argsort(-1)
TRAIN = np.arange(42)%3==0
RULES = ('HalfGap','ChildGap','LowBest','HighRival')
LABEL = ('address','joint')


def check(x,y):
    np.testing.assert_allclose(x,y,atol=1e-12,rtol=0)


def votes(y):
    x = y >= np.max(y,axis=-1,keepdims=True)-1.e-9
    return x / x.sum(-1,keepdims=True)


def cos(data,k,mean):
    shape = data[k][0].shape
    x = data[k][0].copy().view('<f2').reshape(*shape[:-1],512)
    x = x.astype(float) - data[mean]
    return x / np.sqrt((x*x).sum(-1,keepdims=True))


def recalc(a,ids):
    q = cos(a,'query','center16')[:,:,None]
    terms = []
    for name,key in [('half','center32'),('child','center16')]:
        r = cos(a,name,key)
        terms.append(q @ r.swapaxes(-1,-2))
    h,c = terms
    z = np.where((h[...,1] > h[...,0])[...,None],c[...,2:],c[...,:2])
    lower,upper = np.sort(z,axis=-1).transpose(4,0,1,2,3)
    signals = [abs(h[...,1]-h[...,0]),upper-lower,upper,-np.minimum(h[...,1],h[...,0])]
    greedy = (votes(h)[...,None]*votes(c.reshape(*c.shape[:-1],2,2))).reshape(c.shape)
    payload = np.take_along_axis(a['text'][0], IDX[None,None,...,None],3)
    exact = (payload == ids[:,::-1,None]).all(-1)
    def outcome(w):
        p = np.take_along_axis(w, IDX[None,None,...,None],4)[...,0]
        return np.stack([p,p*exact])
    return signals, outcome(votes(c)), outcome(greedy), h, c, exact


def audit_rate(policy,mask,y0,y1,draws):
    keep = mask.mean((1,2,3))
    cost = keep.mean()
    check([cost,2+cost,4+2*cost],[policy['fraction']['estimate'],policy['expansions'],policy['scores']])
    resampled = keep[draws].mean(1)
    check(np.percentile(resampled,[2.5,97.5]),policy['fraction']['ci95'])
    accept = cost <= .55
    for key,lo,hi in zip(LABEL,y0,y1,strict=True):
        first,all_ = (z.mean((1,2,3)) for z in (lo,hi))
        found = np.where(mask,hi,lo)
        actual = found.mean((1,2,3))
        row = policy[key]
        change = (found-lo).ravel()
        check(np.clip(change,0,1).mean(),row['rescues'])
        check(np.clip(-change,0,1).mean(),row['harms'])
        best = np.sort((hi-lo).ravel())
        check(lo.mean()+best[best.size-mask.sum():].sum()/best.size,row['hindsight'])
        check((1-cost)*lo.mean()+cost*hi.mean(),row['random'])
        expected = actual - first - keep*(all_-first)
        metrics = dict(rate=actual,over_full=actual-all_,over_greedy=actual-first,over_local=expected)
        for tag,values in metrics.items():
            sample = values[draws].mean(1)
            check(values.mean(),row[tag]['estimate'])
            check(np.percentile(sample,[2.5,97.5]),row[tag]['ci95'])
        null = first[draws].mean(1)*(1-resampled)+all_[draws].mean(1)*resampled
        check(actual.mean()-row['random'],row['over_random']['estimate'])
        check(np.percentile(actual[draws].mean(1)-null,[2.5,97.5]),row['over_random']['ci95'])
        accept &= row['over_random']['ci95'][0]>0 and row['over_full']['ci95'][0]>-.05
    assert bool(accept)==policy['passed']


def audit(out,f307,f290):
    setup = load(out/'setup.json')
    s = load(out/'verified.json')
    assert s==load(out/'scores.json') and s['setup']==digest(out/'setup.json')
    for k,v in setup['code'].items():
        assert digest(Path(__file__).with_name(k+'.py'))==v
    assert setup['f307']==digest(f307/'verified.json') and setup['f290']==digest(f290/'verified.json')
    assert digest(f290/'panel.npz')==load(f290/'verified.json')['raw']['panel']
    with np.load(f290/'panel.npz') as panel:
        ids = panel['ids'][0].reshape(42,2,4,16)
    rng = np.random.default_rng(3081)
    indices = np.where(~TRAIN)[0]
    draws = np.hstack([np.flatnonzero(indices%2==k)[rng.integers(14,size=(5000,14))] for k in (0,1)])
    for name in ('Next','Mean','Both'):
        path = name+'.npz'
        assert digest(f307/path)==load(f307/'verified.json')['raw'][name]
        assert digest(out/path)==s['raw'][name]
        with np.load(f307/path) as source:
            signals, full, greedy, halves, children, correct = recalc(source,ids)
        with np.load(out/path) as f:
            check(f['half'],halves)
            check(f['child'],children)
            np.testing.assert_array_equal(f['exact'],correct)
            check(f['full'],full)
            check(f['greedy'],greedy)
            reopen = f['reopen']
            cuts = f['thresholds']
        arm = s['arms'][name]
        for k,y in (('full',full),('greedy',greedy)):
            for i,m in enumerate(LABEL):
                check(y[i,~TRAIN].mean(),arm[k][m])
        for i,label in enumerate(RULES):
            for j,r in enumerate((25,50,75)):
                threshold = np.percentile(signals[i][TRAIN],r)
                check(cuts[i,j],threshold)
                act = ((signals[i]<=threshold) | (signals[0]<=1.e-9))[~TRAIN]
                np.testing.assert_array_equal(reopen[i,j],act)
                audit_rate(arm[label+str(r)],act,greedy[:,~TRAIN],full[:,~TRAIN],draws)
    assert s['decision']==('success' if s['arms']['Both']['HalfGap50']['passed'] else 'negative')
    print('F308 CPU check passed',s['decision'])


if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))
