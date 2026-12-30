"""Independent CPU recount of near candidate selection and decision thresholds."""
import sys
from pathlib import Path
import numpy as np
from audit257 import digest,load


def audit(out,f441,f445,f448):
    result = load(out/'verified.json')
    assert result==load(out/'scores.json') and result['setup']==digest(out/'setup.json')
    assert result['raw']==digest(out/'outputs.npz')
    raw,old,history,base = [dict(np.load(f/'outputs.npz')) for f in (out,f441,f445,f448)]
    lex = np.load(f441/'pairs.npz')
    draws = np.random.default_rng(4412).integers(128,size=(5000,128))
    def check(a,b):
        z = a-b
        return [z.sum(),*np.quantile(z[draws].sum(1),[.025,.975])]
    group = {}
    for name in ('Lead4096','Gap4096','Lead16384','Gap16384'):
        p = name+'_'
        r = result[name]
        weights,hits = [],0
        for i,seq in enumerate(history[p+'source'][:,0]):
            q = old[p+'q'][i]
            a,b = raw[p+'ends'][i:i+2]
            eligible = [j for j in range(q-511,q-55) if lex['labels'][seq[j]] and lex['complete'][seq[j+1]]]
            np.testing.assert_array_equal(raw[p+'positions'][a:b],eligible)
            hits += int(old[p+'cue'][i] in eligible)
            lo,hi = old[p+'borders'][i:i+2]
            far = float(old[p+'Learned_rank'][lo:hi].max())
            if not eligible:
                weights.append(1.)
                continue
            near = float(raw[p+'near'][a:b].max())
            weights.append(1/(1+np.exp((near-far)/.07)))
        assert r['exact_near']==hits
        assert r['empty']==int((np.diff(raw[p+'ends'])==0).sum())
        w = np.array(weights)
        gate = w>.5
        np.testing.assert_array_equal(gate,raw[p+'pick'])
        assert r['chosen']==gate.sum()
        scores = {k:base[p+k+'_scores'] for k in ('Recent','Copy','Equal','WrongEqual')}
        a,b = scores['Recent'],scores['Copy']
        np.testing.assert_array_equal(np.where(gate[:,None,None],b,a),raw[p+'Local'])
        np.testing.assert_array_equal(np.where(np.roll(gate,64)[:,None,None],b,a),raw[p+'Shift'])
        predicted = np.log2(np.exp2(a)*(1-w[:,None,None])+np.exp2(b)*w[:,None,None])
        np.testing.assert_allclose(predicted,raw[p+'Relative'],atol=5.e-6,rtol=1.e-6)
        group[name] = {}
        for k in r['wins']:
            z = scores[k] if k in scores else raw[p+k]
            success = ((z[:,0,0]>z[:,0,1])&(z[:,1,1]>z[:,1,0])).astype(int)
            assert success.sum()==r['wins'][k]
            group[name][k] = success
        for k in ['Local','Relative']:
            assert r['delta'][k]==check(group[name][k],group[name]['Copy' if name.startswith('Lead') else 'WrongEqual'])
    for arm in ('Local','Relative'):
        for size in ('4096','16384'):
            def total(k):
                return group['Lead'+size][k]+group['Gap'+size][k]
            for ref in ('Shift','Equal'):
                assert result['combined'+size][arm][ref]==check(total(arm),total(ref))
        safety = all(z[arm].sum()>=.9*z['Recent' if k.startswith('Lead') else 'Copy'].sum() for k,z in group.items())
        a = [result[k+'4096']['delta'][arm] for k in ['Lead','Gap']]
        b = list(result['combined4096'][arm].values())
        for tag,point,limits in [('retention',safety and min(x[0] for x in a)>=10,a),
                                ('value',min(x[0] for x in b)>=5,b)]:
            verdict = 'negative' if not point else 'success' if all(x[1]>0 for x in limits) else 'inconclusive'
            assert result['decision'][arm+'_'+tag]==verdict
    print('F450 CPU candidate and decision audit passed.')


if __name__=='__main__':
    audit(Path(sys.argv[1]),*map(Path,sys.argv[-3:]))
