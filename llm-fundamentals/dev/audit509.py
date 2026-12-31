"""F509. Independent paired cluster audit of donor interventions."""
from pathlib import Path
import sys
import numpy as np
from subword_common import load,digest,HERE,stream

eq = np.testing.assert_array_equal


def audit(out,f257,*folders):
    setup,r = load(out/'setup.json'),load(out/'verified.json')
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    spec = HERE.parent/'tasks/00497-recsa-donor.json'
    assert digest(spec)==setup['spec_sha256'] and load(spec)['plan_sha256']==digest(spec.with_suffix('.md'))
    for k,v in setup['code'].items():
        assert digest(HERE/(k+'.py'))==v
    for n,f in zip([257,415,423,420,431,433,435,480,492,503,505,506],[f257,*folders],strict=True):
        assert digest(f/'verified.json')==setup['f'+str(n)] and load(f/'verified.json')==load(f/'scores.json')
    assert digest(out/'outputs.npz')==r['raw']
    a = dict(np.load(out/'outputs.npz'))
    full = np.load(folders[-1]/'outputs.npz')
    labels = stream(f257,'report')
    for i in range(112):
        end = (i+5)*16384
        assert a['ends'][i]==end
        eq(a['target'][i],labels[end-511:end+1])
        j = int(a['donor'][i])
        assert j==i+56 if i<56 else j==i-56
        assert a['donor'][j]==i and i!=j
    for h in ['1','4']:
        for mode in ['Local','Age','Donor']:
            k = mode+h
            assert a[k+'bits'].shape==a[k+'choice'].shape==(112,512)
            assert np.all(np.isfinite(a[k+'bits'])) and np.min(a[k+'bits'])>=0
            assert 0<=np.min(a[k+'choice']) and np.max(a[k+'choice'])<10000
            if mode!='Donor':
                for v in ['bits','choice']:
                    eq(full[k+'16384'+v],a[k+v][3::4])
        for section,ends in [('Old',[3]),('New',[0,1,2])]:
            cases = np.asarray([[4*j+v for j in (i,i+14) for v in ends] for i in range(14)])
            assert len(np.unique(cases))==cases.size
            obs = r['results'][h][section]
            for mode in ('Age','Local','Donor'):
                z = obs['rows'][mode]
                b,c = (a[mode+h+v][cases] for v in ('bits','choice'))
                gap = b-a['Age'+h+'bits'][cases]
                assert z['changed']==np.count_nonzero(c!=a['Age'+h+'choice'][cases])
                assert z['correct']==np.count_nonzero(c==a['target'][cases])
                assert z['best']==gap.max() and z['harm']==-gap.min()
                np.testing.assert_allclose([z['bits'],z['absolute']],[b.mean(),np.abs(gap).mean()],atol=1e-12,rtol=0)
                avg = gap.mean(axis=(1,2))
                boot = np.random.default_rng(5091).choice(avg,(5000,14),replace=True).mean(1)
                np.testing.assert_allclose(z['saving'],[avg.mean(),*np.percentile(boot,[2.5,97.5])],atol=1e-12,rtol=0)
            local,donor = (obs['rows'][name]['saving'] for name in ['Local','Donor'])
            expected = ('negative' if local[0]<.002 or donor[0]<.002 else
                        'inconclusive' if local[1]<=0 or donor[1]<=0 else 'success')
            same = ('negative' if abs(donor[0])>=.002 else
                    'success' if donor[1]>-.002 and donor[2]<.002 else 'inconclusive')
            assert obs['decision']==dict(utility=expected,equivalent=same)
    print('Verified every paired assignment, both temporal panels, all costs and decisions')


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))
