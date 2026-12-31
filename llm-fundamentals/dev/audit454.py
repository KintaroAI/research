"""F454. Independent CPU check of paired streams, retention and both comparisons."""
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load


def metrics(root,key,scores):
    path = root/(key+'.npz')
    info = scores[key]
    assert info['raw']==digest(path)
    src = dict(np.load(path))
    table = {}
    for case in ('all','Base','Lead4096','Gap4096','Lead16384','Gap16384'):
        a,b,c,d = src[case+'_scores'].reshape(-1,4).T
        table[case] = ((a>b)&(d>c)).astype(int)
        assert table[case].sum()==info[case]
        if key.startswith('Learned'):
            count = len(a)
            lo = src[case+'_slots']*8
            cue = src[case+'_cue'][:,None,None,None,None]
            openings = ((lo<=cue)&(cue<lo+8)).any(-1)
            np.testing.assert_array_equal(openings,src[case+'_hit'])
            assert info['opened'][case]==openings.reshape(2*count,16).any(1).sum()
    for name,x in [('short',src['1024']),('long',src['4096']),('tail',src['4096'][:,3072:])]:
        assert abs(x.mean()-info[name])<1.e-10
        table[name] = -x.mean(1)
    return table


def audit(out,f435,f446):
    r = load(out/'verified.json')
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    setup = load(out/'setup.json')
    for k,f in [('f435',f435),('f446',f446)]:
        assert setup[k]==digest(f/'verified.json')
    base,prev = [load(f/'verified.json') for f in (f435,f446)]
    rng = np.random.default_rng(4541)
    take = np.concatenate([rng.permutation(np.arange(128))<64 for _ in range(256)])
    assert take.reshape(-1,128).sum(1).min()==64
    def verdict(valid,lo):
        return 'negative' if not valid else 'success' if lo>0 else 'inconclusive'
    for kind in ['Dense','Learned']:
        codes = ('negative','inconclusive','success')
        flags = []
        endpoints = {k.lower():metrics(f446,kind+k,prev) for k in ['Intact','Resume']}
        start,a,b = base[kind+'Long'],prev[kind+'Intact'],prev[kind+'Resume']
        for style,mask in [('First',take),('Flip',~take)]:
            arm = kind+style
            v = r[arm]
            path = out/(arm+'-train.npz')
            assert digest(path)==v['log']
            log = np.load(path)
            np.testing.assert_array_equal(log['interrupted'],mask)
            old = np.load(f446/(kind+'Intact-train.npz'))
            for k in ['a','b','start','left','gap','cut','target','rate']:
                np.testing.assert_array_equal(log[k],old[k])
            assert log['steps'].shape==(32768,4) and np.isfinite(log['steps']).all()
            z,usual,word,norm = log['steps'].T
            np.testing.assert_allclose(z,(32*usual+word)/33,rtol=1.e-6)
            assert norm.min()>0
            np.testing.assert_array_equal(log['validation'],v['validation'])
            np.testing.assert_array_equal(log['validation'][0],start['validation'][-1])
            assert log['validation'].max()<4
            for i,s in zip([512,2048,8192,16384,32768],v['states'],strict=True):
                assert s==digest(out/f'{arm}-{i}.pt')
            results = metrics(out,arm,r)
            for key,values in endpoints.items():
                for k,x in results.items():
                    effect = x-values[k]
                    samples = np.random.default_rng(4352).choice(effect,size=(5000,len(x))).mean(1)
                    np.testing.assert_allclose(v[key][k],[effect.mean(),*np.percentile(samples,[2.5,97.5])])
            safe = all(v['Lead4096']>=.9*e['Lead4096'] and v['all']>=.9*e['all'] and
                       v['long']<=e['long']+.03 for e in [start,a])
            primary = v['Gap4096']>=max(32,a['Gap4096']+10)
            long = v['Gap16384']>=max(20,a['Gap16384']+10)
            trade = v['Gap4096']>=max(10,.8*b['Gap4096']) and v['Lead4096']>=b['Lead4096']+10
            flags.append(dict(recovery=verdict(primary and safe,v['intact']['Gap4096'][1]),
                              extension=verdict(long,v['intact']['Gap16384'][1]),
                              trade=verdict(trade and safe,v['resume']['Lead4096'][1])))
            assert flags[-1]==v['decision']
        assert r[kind]=={k:min([z[k] for z in flags],key=codes.index) for k in flags[0]}
    print('F454 CPU verified complementary practice, all scores, contrasts and outcomes.')


if __name__=='__main__':
    audit(*map(Path,[sys.argv[1],sys.argv[-3],sys.argv[-1]]))
