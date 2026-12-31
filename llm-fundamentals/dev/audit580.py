"""F580. CPU audit by log-space sequence likelihoods and prefix differencing."""
from pathlib import Path
import sys

import numpy as np

from audit524 import archive,close,replay
from audit573 import work,decision
from audit576 import policies
from recsa_firstprior_data import bind
from recsa_utility_data import archive as original
from subword_common import load,digest

eq = np.testing.assert_array_equal
ARMS = ('First','Random','Visible','Address')


def weights(prior,a,b):
    u = np.minimum(1.-1.e-12,np.maximum(prior/.75,1.e-12))
    if a==1. and b==0.:
        return prior.copy()
    return .75*np.exp(-np.logaddexp(0.,a*np.log((1-u)/u)-b))


def mixture(p,z):
    w = np.stack((1-p,p),1)
    return replay(w,z[:,:2])


def fitting(originals,rows,r,raw):
    prior = originals[:,1]
    base,older = -rows[:,:2].sum(2).T*np.log(2.)
    cost = np.empty((51,101))
    u = np.clip(prior/.75,1.e-12,1.-1.e-12)
    logodds = np.log(u/(1-u))
    # Natural log sum, accumulating all slopes for each offset.
    for j in range(101):
        z = (j-50)/10+np.arange(51)[:,None]/20*logodds
        w = .75*np.exp(-np.logaddexp(0.,-z))
        if j==50:
            w[20] = prior
        with np.errstate(divide='ignore'):
            logp = np.logaddexp(np.log1p(-w)+base,np.log(w)+older)
        cost[:,j] = -logp.mean(1)/(32*np.log(2.))
    close(cost,raw['grid'])
    candidates = dict(Original=[(20,50)],Offset=[(20,j) for j in range(101)],
                      Constant=[(0,j) for j in range(101)],Calibrated=list(np.ndindex(cost.shape)))
    for k,cells in candidates.items():
        i,j = min(cells,key=lambda ij:(cost[ij],ij))
        f = r['fits'][k]
        a,b = i/20.,(j-50)/10.
        assert f['slope']==a and f['intercept']==b
        p = weights(prior,a,b)
        close(f['bits'],cost[i,j])
        close(f['bits'],mixture(p,rows).mean())
        close(f['mean'],p.mean())


def check_summary(row,gain):
    close(row['balanced'],gain.mean())
    for i,k in enumerate(('present','missing')):
        d = gain[i].sum(1)
        loss = np.maximum(-d,0)
        q = row[k]
        assert q['harmed']==np.count_nonzero(loss)
        close([q['saved'],q['first'],q['lost'],q['worst']],
              [d.mean()/32,gain[i,:,0].mean(),loss.sum(),loss.max()])


def assessment(e,mask,raw,r,views,ix):
    recent = views[:,0]
    both = e['Both_cost']
    close(r['recent'],recent.mean())
    check_summary(r['both'],(recent-both)[ix])
    work(mask['Both'],r['both'],e['Both_counts'])
    full = (recent-both)[ix].mean(2)
    rng = np.random.default_rng(5491)
    select = np.hstack([rng.integers(a,a+12,size=(5000,12)) for a in (0,12)])
    repetitions = np.stack([np.bincount(x,minlength=24) for x in select])/24

    def ci(y):
        x = np.array([m.mean() for m in np.split(y,24)])
        return [y.mean(),*np.quantile(repetitions@x,[.025,.975])]

    for name,f in r['fits'].items():
        p = weights(e['First_w'][:,1],f['slope'],f['intercept'])
        close(raw[name+'_mass'],p)
        one = raw[name+'_cost']
        close(mixture(p,views),one)
        t = r['methods'][name]
        gains = {}
        for k in ARMS:
            use = mask[k]
            eq(use,e[k+'_take'])
            eq(use.reshape(-1,64).sum(1),0 if k=='First' else 32)
            if name=='Original':
                close(np.where(use[:,None],both,one),e[k+'_cost'])
            w = e['Both_w'].copy()
            mass = p[~use]
            w[~use] = np.stack((1-mass,mass,np.zeros_like(mass)),1)
            actual = replay(w,views)
            close(actual,np.where(use[:,None],both,one))
            gains[k] = (recent-np.where(use[:,None],both,one))[ix]
        expected = (full+gains['First'].mean(2)).mean(0)/2
        close(t['expected'],expected.mean())
        for k,v in gains.items():
            row = t['rows'][k]
            check_summary(row,v)
            use = mask[k]
            assert row['single']==(~use).sum()
            close(row['first_weight'],p[~use].mean())
            cheap = work(use,row,e[k+'_counts'])
            old = (recent-e[k+'_cost'])[ix]
            gain = v.mean(2)
            close(row['retained'],v.mean()/full.mean())
            diff = v-old
            checks = dict(gain=diff.mean((0,2)),first=diff[:,:,0].mean(0),
                          present=diff[0].mean(1),missing=diff[1].mean(1),
                          harm_change=(gain[1]<0)*1.-(old[1].sum(1)<0),
                          above90=gain.mean(0)-.90*full.mean(0),
                          harm=(gain[1]<0)*1.-(full[1]<0),extra=full[1]-gain[1],
                          advantage=gain.mean(0)-expected,sampled=(v-gains['Random']).mean((0,2)))
            effects = {j:ci(y) for j,y in checks.items()}
            for j,z in effects.items():
                close(z,row['effects'][j])
            if k in ('Visible','Address'):
                status = t['status'][k]
                x = effects['gain']
                adv = effects['advantage']
                ok = cheap and v.mean()>=.95*full.mean() and adv[0]>0
                ok &= effects['harm'][0]<=.02 and effects['extra'][0]<=.001
                clear = effects['extra'][2]<.002 and effects['above90'][1]>0 and adv[1]>0
                assert status['target']==decision(ok,clear)
                assert status['improved']==decision(x[0]>0,x[1]>0)
                assert status['decision']==decision(ok and x[0]>0,clear and x[1]>0)
    assert r['status']==r['methods']['Calibrated']['status']
    assert r['decision']==r['status']['Visible']['decision']


def main(out,root):
    spec,paths = bind(root)
    cfg,r = load(out/'setup.json'),load(out/'verified.json')
    assert r==load(out/'scores.json') and digest(out/'setup.json')==r['setup']
    assert all(cfg[k]==v for k,v in spec.items()) and all(x['value']==0 for x in cfg['observations'])
    raw = archive(out,r,'priors')
    z = original(paths[576],'training')
    close(mixture(z['First_w'][:,1],z['read']),z['First_cost'])
    fitting(z['First_w'],z['read'],r,raw)
    e = original(paths[576],'evaluation')
    mask = policies(z,e)
    f = original(paths[555],'Mix','read')
    base = original(paths[549],'Even-Shared','read')
    views = np.column_stack((base['read'][:,:1],f['read']))
    close(replay(e['Both_w'],views),e['Both_cost'])
    ix = original(paths[573],'trace','pairs')['pairs']
    eq(views[ix[0],0],views[ix[1],0])
    for k,d in [('training',z),('test',e)]:
        u = d['First_w'][:,1]/.75
        assert r['clip'][k]==np.count_nonzero(u!=np.clip(u,1.e-12,1-1.e-12))
        assert r['deviation'][k]<=2.e-11
    assessment(e,mask,raw,r,views,ix)
    print('Confirmed all scalar fits, fixed decisions, issued prices, workloads, intervals and decisions.')


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
