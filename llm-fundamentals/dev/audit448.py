"""CPU check of probability mixtures and paired decisions for F448."""
import sys
from pathlib import Path
import numpy as np
from audit257 import digest,load


def audit(out,old):
    r = load(out/'verified.json')
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    assert load(out/'setup.json')['f445']==digest(old/'verified.json')
    assert r['raw']==digest(out/'outputs.npz')
    archive,source = [dict(np.load(f/'outputs.npz')) for f in (out,old)]
    draw = np.random.default_rng(4412).integers(128,size=(5000,128))
    def paired(a,b):
        diff = a-b
        return [diff.sum(),*np.percentile(diff[draw].sum(1),[2.5,97.5])]
    wins = {}
    for name in ['Lead4096','Gap4096','Lead16384','Gap16384']:
        p = name+'_'
        recent,copy,wrong = [np.exp2(source[p+k+'_scores']) for k in ['Recent','Copy','Wrong']]
        prior = archive[p+'Recent_costs'].sum(2)-archive[p+'Copy_costs'].sum(2)
        odds = 2.**prior
        alpha,beta = (odds/(1+odds))[...,None],(1/(1+odds))[...,None]
        assert r[name]['n_copy']==int((prior>0).sum())
        assert abs(r[name]['weight']-alpha.mean())<1.e-11
        assert abs(r[name]['gain']-prior.mean())<1.e-11
        expected = dict(Recent=recent,Copy=copy,WrongEqual=(wrong+recent)/2,Equal=(recent+copy)/2,
               Choose=np.where(prior[...,None]>0,copy,recent),Soft=beta*recent+alpha*copy,
               Shift=np.roll(beta,64,axis=0)*recent+np.roll(alpha,64,axis=0)*copy)
        table = {}
        for key,value in expected.items():
            np.testing.assert_allclose(archive[p+key+'_scores'],np.log2(value),atol=1.e-10,rtol=0)
            # Use recorded output precision to resolve exact ties.
            a,b,c,d = archive[p+key+'_scores'].reshape(-1,4).T
            table[key] = ((a>b)&(d>c)).astype(int)
            assert table[key].sum()==r[name]['wins'][key]
        ref = table['WrongEqual' if name.startswith('Gap') else 'Copy']
        for arm in ['Equal','Choose','Soft']:
            assert r[name]['delta'][arm]==paired(table[arm],ref)
        wins[name] = table
    for size in ['4096','16384']:
        def total(k):
            return wins['Gap'+size][k]+wins['Lead'+size][k]
        for key in ['Equal','Shift']:
            assert r['combined'+size][key]==paired(total('Soft'),total(key))
    for arm in ['Soft','Equal','Choose']:
        safe = all(v[arm].sum()>=.9*v['Recent' if k.startswith('Lead') else 'Copy'].sum() for k,v in wins.items())
        diff = np.array([r[k+'4096']['delta'][arm] for k in ['Lead','Gap']])
        success = ('negative' if not safe or diff[:,0].min()<10 else
                   'success' if diff[:,1].min()>0 else 'inconclusive')
        assert r['decision'][arm]==success
    point,lo,_ = np.min(list(r['combined4096'].values()),axis=0)
    assert r['decision']['adaptive']==('negative' if point<5 else 'inconclusive' if lo<=0 else 'success')
    print('F448 audited all mixtures, wins, decisions and paired intervals.')


if __name__=='__main__':
    audit(Path(sys.argv[1]),Path(sys.argv[-1]))
