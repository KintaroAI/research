"""F513. CPU reconstruction of donor assignments, work, scores and clustered intervals."""
from pathlib import Path
import sys
import numpy as np
from subword_common import HERE,load,digest
import audit508

eq = np.testing.assert_array_equal


def interval(x):
    n = len(x)//2
    draws = np.random.default_rng(5131).choice(n,(5000,n),replace=True)
    p = (x[:n]+x[n:])/2.
    return [float(p.mean()),*np.percentile(p[draws].mean(1),[2.5,97.5]).tolist()]


def audit(out,*sources):
    parent = sources[-1]
    audit508.audit(parent,*sources[:-1])
    s,r = load(out/'setup.json'),load(out/'verified.json')
    assert load(out/'scores.json')==r and digest(out/'setup.json')==r['setup']
    assert s['f508']==digest(parent/'verified.json') and r['raw']==digest(out/'outputs.npz')
    spec = HERE.parent/'tasks/00501-recsa-exchange.json'
    assert s['spec_sha256']==digest(spec) and digest(spec.with_suffix('.md'))==load(spec)['plan_sha256']
    for k,v in s['code'].items():
        assert digest(HERE/(k+'.py'))==v
    a = dict(np.load(out/'outputs.npz'))
    with np.load(parent/'outputs.npz') as saved:
        for k in saved.files:
            if not k.startswith('Search8_'):
                eq(saved[k],a[k],strict=True)
    eq(a['stories'],np.r_[192:384,0:192])
    eq(a['windows'],np.r_[32:64,0:32])
    eq(a['Exchange_leaves'],np.roll(a['given'],192,axis=0))
    cost = audit508.budget(16)
    for w in a['Exchange_work']:
        eq(w,cost)
    assert cost[:,0,0].max()==64 and cost[:,1:,0].max()==128
    for i,t in enumerate(a['q']):
        donor = a['stories'][i]
        count = cost[t,2,1]
        leaf = a['Exchange_leaves'][i].reshape(32,128)
        if t==a['q'][donor]:
            eq(a['Search16_leaves'][donor],a['Exchange_leaves'][i])
        assert (leaf[:,count:]==-1).all()
        valid = leaf[:,:count]
        assert (valid[:,-1]==t).all() and valid.min()>=0 and (np.diff(valid)>0).all()
        assert (valid[:,::8]%8==0).all()
        for j in range(1,8):
            eq(valid[:,j::8],valid[:,:count-j:8]+j)
    wins = {}
    for arm in ('Full','Recent16','Search16','Exchange'):
        bits,z = a[arm+'_bits'],a[arm+'_scores']
        assert bits.shape==(64,4096) and z.shape==(384,2,2)
        assert np.isfinite(bits).all() and np.isfinite(z).all() and bits.min()>=0 and z.max()<=0
        wins[arm] = audit508.win(z)
        row = r['rows'][arm]
        assert row['pairs']==wins[arm].sum() and row['held']==(wins[arm]*wins['Full']).sum()
        assert row['bits']==bits.mean() and row['correct']==(a[arm+'_choice']==a['target']).sum()
        assert row['first']==(a[arm+'_first']==a['tgt']).sum()
        if arm!='Full':
            assert row['both']==sum(all(c in view for view in pair)
                                   for c,pair in zip(a['cue'],a[arm+'_leaves'],strict=True))
    assert len(r['contrasts'])==5
    for contrast,vals in r['contrasts'].items():
        left,right = contrast.split('_')
        diff = wins[left]-wins[right]
        assert vals['wins']==(diff>0).sum() and vals['losses']==(diff<0).sum()
        assert vals['changed']==(a[left+'_choice']!=a[right+'_choice']).sum()
        assert vals['gain']==interval(384*diff)
        assert vals['saving']==interval((a[right+'_bits']-a[left+'_bits']).mean(1))
    main = r['contrasts']['Search16_Exchange']
    for name,metric,limit in [('alignment','gain',20),('cost','saving',.01)]:
        ci = main[metric]
        audit508.grade(r[name],ci[0]>=limit,ci[1]>0)
    print('Verified source panels, exchange directions, query addresses, work, scores and pair bootstrap')


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))
