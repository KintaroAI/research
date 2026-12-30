"""Independent F236 interval attention, coverage and count checks."""
import numpy as np


def check_cover(a,l,q):
    """Test the partition using an independently sorted list of boundaries."""
    ok = l>=0
    assert np.all(l[ok]<16)
    a,w = a[ok].astype(int),1<<l[ok].astype(int)
    rank = a.argsort()
    assert not np.any(a%w)
    assert np.array_equal(a[rank],np.cumsum(w[rank])-w[rank])
    assert int(w.sum())==q+1
    return np.repeat(w[rank],w[rank])


def direct(z,q,a,l):
    """Recover original slices then repeat each mean with its full multiplicity."""
    outs = []
    for h in range(z.shape[1]):
        sizes = check_cover(a[h],l[h],q)
        kv = z[:q+1,h,1:].astype(float)
        for w in np.unique(sizes):
            if w>1:
                first = np.flatnonzero((sizes==w)&(np.arange(len(sizes))%w==0))
                ids = first[:,None]+np.arange(w)
                kv[ids] = kv[ids].mean(axis=1,keepdims=True)
        logits = kv[:,0]@z[q,h,0].astype(float)/np.sqrt(kv.shape[-1])
        mass = np.exp(logits-logits.max())
        outs.append((mass/mass.sum())@kv[:,1])
    return np.concatenate(outs)


def check(data,seed=236):
    passed = True
    for results in data['results'].values():
        choices = {}
        for name,r in results.items():
            v = np.array(r['scores'])
            choices[name] = (v[:,0,0]>v[:,0,1])&(v[:,1,1]>v[:,1,0])
            assert int(choices[name].sum())==r['both']
            assert abs(r['correct_bits']+np.mean([v[:,0,0],v[:,1,1]]))<1e-8
        for arm in ['Base','Shift']:
            diff = choices['Key32'].astype(float)-choices[arm]
            draw = np.random.default_rng(seed).integers(0,len(diff),(5000,len(diff)))
            passed &= diff.mean()>=.05 and np.percentile(diff[draw].mean(1),2.5)>0
            assert int(sum(diff>0))==results['Key32']['vs'][arm]['won']
            assert int(sum(diff<0))==results['Key32']['vs'][arm]['lost']
        assert results['Key32']['cost']['splits']==results['Shift']['cost']['splits']
        passed &= results['Key32']['correct_bits']<results['Base']['correct_bits']
    assert data['decision']==('success' if passed else 'negative')
