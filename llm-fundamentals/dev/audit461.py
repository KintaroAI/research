"""F461. Recount access separately from answers and audit the auxiliary scores on CPU."""
from pathlib import Path
import sys
import numpy as np
from audit257 import load,digest
from audit454 import metrics


def targeted(f,k):
    data = np.load(f/(k+'.npz'))
    counts = {}
    for case in ('all','Base','Lead4096','Gap4096','Lead16384','Gap16384'):
        slots = data[case+'_slots'][:,:,3,0,:]
        counts[case] = sum(int(t//8 in ix) for t,edits in zip(data[case+'_cue'],slots,strict=True)
                           for ix in edits)
    return counts


def audit(out,f435,f446):
    r = load(out/'verified.json')
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    cfg = load(out/'setup.json')
    for key,root in [('f435',f435),('f446',f446)]:
        assert cfg[key]==digest(root/'verified.json')
    reference = load(f446/'verified.json')
    start = load(f435/'verified.json')['LearnedLong']
    intact = reference['LearnedIntact']
    base,a,b = 'LearnedResume','LearnedAddress','LearnedOffset'
    rows = {base:metrics(f446,base,reference)}
    counts = {base:targeted(f446,base)}
    log = np.load(f446/(base+'-train.npz'))
    for key in [a,b]:
        rows[key] = metrics(out,key,r)
        counts[key] = targeted(out,key)
        assert r[key]['head']==counts[key]
        f = out/(key+'-train.npz')
        assert r[key]['log']==digest(f)
        v = np.load(f)
        np.testing.assert_array_equal(v['validation'],r[key]['validation'])
        np.testing.assert_array_equal(v['validation'][0],start['validation'][-1])
        assert np.isfinite(v['validation']).all() and v['validation'].max()<4
        for i,sha in zip([512,2048,8192,16384,32768],r[key]['states'],strict=True):
            assert sha==digest(out/f'{key}-{i}.pt')
        for name in ('a','b','target','left','gap','cut','rate','start'):
            np.testing.assert_array_equal(v[name],log[name])
        first = log['target']-log['gap']-(log['b']-log['a'])
        if key==b:
            first += np.where((first//64)%2==0,64,-64)
        np.testing.assert_array_equal(first,v['cue'])
        assert (first//64<(v['target']-1)//64).all()
        steps = v['steps']
        assert steps.shape==(32768,7) and np.isfinite(steps).all()
        assert (steps[:,3]>0).all() and (steps[:,4:]>=-1.e-6).all()
        np.testing.assert_allclose(steps[:,0],(32*steps[:,1]+steps[:,2])/33+
                                   steps[:,4:].sum(1)/150,atol=1.e-6)
    assert counts[base]==r['Plain']['head']
    for item in rows[base]:
        key = 'Plain'
        if item not in ['short','long','tail']:
            assert r[key][item]==int(rows[base][item].sum())
        for other in [base,b]:
            diff = rows[a][item]-rows[other][item]
            sample = np.random.default_rng(4352).choice(diff,size=(5000,len(diff))).mean(1)
            np.testing.assert_allclose(r['change'][other][item],
                                       [diff.mean(),*np.percentile(sample,[2.5,97.5])])

    def check(label,goal,gate):
        threshold = max(goal,10+max(rows[i][label].sum() for i in (base,b)))
        if not gate or rows[a][label].sum()<threshold:
            return 'negative'
        if all(r['change'][i][label][1]>0 for i in [base,b]):
            return 'success'
        return 'inconclusive'
    keep = all(rows[a][key].sum()>=.9*max(ref[key] for ref in (start,intact)) for key in ('all','Lead4096'))
    keep &= -rows[a]['long'].mean()<=min(start['long'],intact['long'])+.03
    exposure = counts[a]['Gap4096']>=max(64,32+max(counts[i]['Gap4096'] for i in (base,b)))
    assert r['outcomes']==dict(mechanism=check('Gap4096',10,exposure),
        recovery=check('Gap4096',32,exposure and keep),extension=check('Gap16384',20,True))
    assert r['decision']==r['outcomes']['recovery']
    print('CPU verified both auxiliary objectives, address labels, exposures, responses and paired outcomes.')


if __name__=='__main__':
    audit(*map(Path,[sys.argv[1],sys.argv[-3],sys.argv[-1]]))
