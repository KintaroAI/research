"""Check F541 on CPU by solving for scales without sorted prefixes."""
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load

TOL = 2.e-11
EQ = np.testing.assert_array_equal


def close(x,y):
    np.testing.assert_allclose(x,y,rtol=0.,atol=TOL)


def softmax(z):
    z = z.astype(np.float64)
    return np.exp(z-np.logaddexp.reduce(z,axis=1)[:,None])


def solve(a,r,t):
    # Begin with all coordinates eligible. Once a coordinate lies on the
    # floor, the next normalization step cannot raise its relative price.
    ratio = t*a/r
    c = np.ones(len(a))
    prev = np.zeros_like(a,dtype=bool)
    for _ in range(128):
        fixed = ratio>=c[:,None]
        if np.array_equal(fixed,prev):
            break
        assert not (prev&~fixed).any()
        c = (1.-(t*a*fixed).sum(1))/(r*(~fixed)).sum(1)
        prev = fixed
    else:
        raise ValueError('projection failed to settle')
    return c


def ci(x):
    words = x.reshape(3,16,-1).sum(2)/(len(x)//48)
    draw = np.random.default_rng(5411).integers(16,size=(5000,3,16))
    means = sum(words[j][draw[:,j]].sum(1) for j in range(3))/48
    return np.r_[x.mean(),np.quantile(means,[.025,.975])]


def audit(case,path,archive,targets,report):
    assert digest(path)==report['raw']
    raw = dict(np.load(path))
    a,r = [softmax(archive['logits'][archive[k+'_idx']]) for k in ('Age4','Hard')]
    EQ(targets,raw['target'])
    assert len(targets)==len(a) and a.shape==r.shape and a.shape[1]==10000
    first = a.argmax(1)==targets
    price = -np.log2(a[np.arange(len(a)),targets])
    losses = {}

    def count(arm,p):
        summary = report[arm]
        normal = np.abs(p.sum(1)-1)
        assert normal.max()<TOL
        losses[arm] = loss = -np.log2(p[np.arange(len(p)),targets])
        selected = p.argmax(1)
        EQ(raw[arm+'_first'],selected)
        close(loss,raw[arm+'_loss'])
        close(loss.mean(),summary['bits'])
        gain = price-loss
        close(ci(gain),summary['saved'])
        close(gain.reshape(3,-1).mean(1),summary['roles'])
        close(max(-gain),summary['max'])
        assert int((gain<-.05-TOL).sum())==summary['over']
        before,after = first,selected==targets
        assert after.sum()==summary['first']
        assert np.count_nonzero(before&~after)==summary['lost']
        assert np.count_nonzero(after&~before)==summary['fixed']
        delta = np.log2(a)-np.log2(p)
        close(delta.max(1),raw[arm+'_worst'])
        close(delta.max(),summary['maximum'])
        close(normal,raw[arm+'_error'])
        return delta.max()

    count('Age4',a)
    count('Hard',r)
    checked = 0
    for b in (.01,.02,.05,.10,.25,.50,1.):
        t = np.exp2(-b)
        # Equivalent scalar interval by coordinate-wise admissibility.
        upper = np.divide((1.-t)*a,a-r,out=np.ones_like(a),where=a>r)
        tight = np.minimum(1.,upper.min(1))
        scales = {'Fixed':np.full(len(a),1.-t),'Tight':tight,'Floor':solve(a,r,t)}
        for which,c in scales.items():
            arm = format(b,'.2f')+which
            close(c,raw[arm+'_scale'])
            close(c.mean(),report[arm]['scale'])
            if which=='Floor':
                p = np.maximum(t*a,r*c[:,None])
            else:
                p = a+(r-a)*c[:,None]
            assert count(arm,p)<=b+TOL
            hits = (np.abs(p/a-t)<=TOL).sum(1)
            EQ(hits,raw[arm+'_bound'])
            assert hits.sum()==report[arm]['bound']
            checked += p.size
    for k in ('Fixed','Tight'):
        close(ci(losses['0.05'+k]-losses['0.05Floor']),report['advantages'][k])
    print(case,len(a),'queries verified',flush=True)
    return checked


def main(out,prev):
    verified = load(out/'verified.json')
    assert verified==load(out/'scores.json')
    assert verified['setup']==digest(out/'setup.json')
    cfg = load(out/'setup.json')
    assert cfg['f534']==digest(prev/'verified.json')
    assert all(x['value']==0 for x in cfg['observations'])
    original = load(prev/'verified.json')
    x = np.load(prev/'panel.npz')['target']
    checked = 0
    for group,lo,hi in [('Transfer',96,480),('Familiar',480,672),('Absent',96,480),('Singleton',672,768)]:
        p = prev/(group+'.npz')
        assert digest(p)==original[group]['raw']
        checked += audit(group,out/(group+'.npz'),dict(np.load(p)),x[lo:hi],verified[group])
    assert checked==10560000*21
    main = verified['Transfer']
    ref = main['0.05Floor']
    expected = {'protection':'success'}
    for name,miss,uncertain in [
        ('retention',ref['saved'][0]*2<main['Hard']['saved'][0] or min(ref['roles'])<0,ref['saved'][1]<=0),
        ('allocation',any(v[0]<.10 for v in main['advantages'].values()),
                      any(v[1]<=0 for v in main['advantages'].values()))]:
        expected[name] = 'negative' if miss else 'inconclusive' if uncertain else 'success'
    assert verified['decision']==expected
    print('F541 CPU projection and loss audit passed across',checked,'individual constraints')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
