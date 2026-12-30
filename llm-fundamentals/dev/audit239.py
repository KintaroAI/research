"""F239. Entropy-based verification and paired decision independently of the GPU path."""
import numpy as np


def js(a,b):
    def norm(x):
        x = x.astype('float64')
        p = np.exp(x-x.max(axis=-1,keepdims=True))
        return p/p.sum(axis=-1,keepdims=True)
    def entropy(p):
        return -(p*np.log2(np.maximum(p,1e-300))).sum(axis=-1)
    p,q = norm(a),norm(b)
    return entropy((p+q)/2)-(entropy(p)+entropy(q))/2


def check(data):
    passes = []
    for result in data['results'].values():
        d = {}
        for a,row in result['values'].items():
            v = np.asarray(row['js'])
            assert v.shape==(192,) and np.isfinite(v).all()
            assert v.min()>-1e-12 and v.max()<=1+1e-12
            d[a] = (v[::2]+v[1::2])/2
            r = result['summary'][a]
            assert abs(v.mean()-r['js'])<1e-12 and sum(row['agree'])==r['agreement']
        assert result['values']['Key4']['live']==result['values']['Shift4']['live']
        assert result['values']['Key32']['live']==result['values']['Shift']['live']
        good = True
        for b in ('Base','Shift4'):
            draws = np.random.default_rng(239).choice(d[b]-d['Key4'],size=(5000,96))
            lower = np.quantile(draws.mean(1),.025)
            good &= d['Key4'].mean()<=.8*d[b].mean() and lower>0
        assert good==result['passed']
        passes.append(good)
    assert data['decision']==('success' if all(passes) else 'negative')
