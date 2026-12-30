"""F446. Verify schedules, paired metrics, endpoints and decisions without torch."""
import sys
from pathlib import Path
import numpy as np
from audit257 import digest,load


def audit(out,f257,f435,f441):
    setup = load(out/'setup.json')
    results = load(out/'verified.json')
    assert results==load(out/'scores.json') and results['setup']==digest(out/'setup.json')
    for tag,folder in [('f435',f435),('f441',f441)]:
        assert setup[tag]==digest(folder/'verified.json')
    initial = load(f435/'verified.json')
    n = (f257/'train.bin').stat().st_size//2
    rng = np.random.default_rng(4461)
    a,b = np.load(f441/'pairs.npz')['pairs'][rng.permutation(32768)].astype('i8').T
    start = 130000000+rng.permutation((n-130000000)//4097)[:32768]*4097
    gap = rng.integers(128,3073,32768)
    left = rng.integers(0,3842-b+a-gap)
    cut = rng.integers(a+24,b-23)
    position = left+gap+(b-a)+128
    rate = np.minimum(np.arange(1,32769)/512,1)*.00004
    rate[-6144:] *= np.linspace(.01,1,6145)[-2::-1]
    history = [512,2048,8192,16384,32768]
    for kind in ('Dense','Learned'):
        data = []
        for style in ('Intact','Resume'):
            key = kind+style
            r = results[key]
            trace = out/(key+'-train.npz')
            assert digest(trace)==r['log']
            log = np.load(trace)
            assert log['steps'].shape==(32768,4) and np.isfinite(log['steps']).all()
            z,normal,target,norm = log['steps'].T
            np.testing.assert_allclose(z,(32*normal+target)/33,rtol=1.e-6)
            assert np.min(norm)>0
            for k,v in dict(a=a,b=b,start=start,gap=gap,left=left,cut=cut,target=position).items():
                np.testing.assert_array_equal(v,log[k])
            np.testing.assert_allclose(log['rate'],rate,atol=1.e-14,rtol=0)
            np.testing.assert_array_equal(log['validation'],r['validation'])
            np.testing.assert_array_equal(log['validation'][0],initial[kind+'Long']['validation'][-1])
            assert log['validation'].max()<4
            for i,v in zip(history,r['states'],strict=True):
                assert v==digest(out/f'{key}-{i}.pt')
            assert digest(out/(key+'.npz'))==r['raw']
            raw = dict(np.load(out/(key+'.npz')))
            metrics = {}
            for name in ('all','Base','Lead4096','Gap4096','Lead16384','Gap16384'):
                score = raw[name+'_scores']
                w = ((score[:,0,0]>score[:,0,1])&(score[:,1,1]>score[:,1,0])).astype(int)
                metrics[name] = w
                assert r[name]==int(w.sum())
                if kind=='Learned':
                    hit = raw[name+'_hit']
                    assert r['opened'][name]==int(np.any(hit.reshape(*hit.shape[:2],-1),axis=2).sum())
            for k,window in [('short',raw['1024']),('long',raw['4096']),('tail',raw['4096'][:,-1024:])]:
                metrics[k] = -window.mean(1)
                assert abs(r[k]-window.mean())<1.e-10
            data.append(metrics)
        delta = results[kind]['change']
        for k in data[0]:
            diff = data[1][k]-data[0][k]
            draw = np.random.default_rng(4352).choice(diff,size=(5000,len(diff)))
            np.testing.assert_allclose(delta[k],[diff.mean(),*np.percentile(draw.mean(1),[2.5,97.5])])
        x,y = results[kind+'Intact'],results[kind+'Resume']
        safe = all(y['all']>=.9*t['all'] and y['Lead4096']>=.9*t['Lead4096'] and
                   y['long']<=t['long']+.03 for t in (x,initial[kind+'Long']))
        for claim,k,m in [('recovery','Gap4096',32),('extension','Gap16384',20)]:
            ok = (safe or claim=='extension') and y[k]>=max(m,x[k]+10)
            expected = 'negative' if not ok else 'success' if delta[k][1]>0 else 'inconclusive'
            assert results[kind][claim]==expected
    print('F446 CPU audit of schedules, targets, logs, scores, exposures and verdicts passed')


if __name__=='__main__':
    audit(*map(Path,[*sys.argv[1:3],*sys.argv[-2:]]))
