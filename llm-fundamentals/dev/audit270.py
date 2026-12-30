"""F270. Recount recovery from the actual serialized bit streams and update log."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from audit257 import load,digest
from audit266 import pack_reference,measure as quality


def stop(history):
    rows = [history[str(k)] for k in (15000,20000)]
    return all(r['acc']-r['donor']<.1 for r in rows) or all(r['leaf']<.85 for r in rows)


def interval(diff):
    ids = np.random.default_rng(2701).integers(0,len(diff),size=(5000,len(diff)),dtype='i4')
    return dict(delta=float(diff.mean()),ci95=np.quantile(diff[ids].mean(1),[.025,.975]).tolist())


def measure(ids,r):
    a = quality(ids,r['pred'],r['cost'],r['donor'],r['wire'])
    usage = np.unpackbits(r['wire'],axis=1,bitorder='little').mean(0)
    x = usage[(usage>0)&(usage<1)]
    entropy = -(x*np.log2(x)+(1-x)*np.log2(1-x)).sum()
    a.update(leaf=float((ids==r['leaf']).mean()),uncut=float((ids==r['unconstrained']).mean()),
             replace=(ids==r['replaced']).mean((1,2)).tolist(),usage=usage.tolist(),
             entropy=float(entropy),constant=int(len(usage)-len(x)))
    return a


def decision(arms,ref):
    for n in ('Sign','Ramp'):
        a = arms[n]
        if a['bytes']==64 and a['acc']>=max(.90,ref-.05,a['shuffle']+.3):
            return 'success'
    return 'negative'


def recount(out,f257,f263,f266):
    meta = load(out/'setup.json')
    result = load(out/'scores.json')
    assert result==load(out/'verified.json') and result['setup']==digest(out/'setup.json')
    files = Path(__file__).parent
    spec = files.parent/'tasks/00258-subword-binary.json'
    assert digest(spec)==meta['spec_sha256'] and load(spec)['plan_sha256']==digest(spec.with_suffix('.md'))
    for name,h in meta['code'].items():
        assert digest(files/(name+'.py'))==h
    for key,src in [('f257',f257),('f263',f263),('f266',f266)]:
        assert digest(src/'verified.json')==meta[key]
    assert all(row['value']==0 for row in meta['observations'])
    assert set(load(out/'agreement.json'))=={'Sign','Ramp','Two'}
    assert max(load(out/'agreement.json').values())<=1e-5
    corpus = load(f257/'verified.json')['splits']
    for split in ('train','report'):
        assert digest(f257/(split+'.bin'))==corpus[split]['sha']
    ids = np.fromfile(f257/'report.bin',dtype='<u2')[np.arange(2048)[:,None]*768+np.arange(64)]
    starts = np.random.default_rng(2701).integers(corpus['train']['tokens']-63,size=(40000,32))
    assert sha256(starts).hexdigest()==meta['starts']
    ref = load(f266/'verified.json')['arms']['Mean']
    assert meta['baseline']=={str(i):ref['root'+str(i)]['acc'] for i in (1,2)}
    passes = []
    wins = {}
    for name,size in [('Sign',1),('Ramp',1),('Two',2)]:
        info = result['updates'][name]
        n = info['steps']
        h = info['history']
        assert n==(20000 if stop(h) else 40000)
        assert set(map(int,h))=={k for k in (0,500,2000,5000,10000,15000,20000,30000,40000) if k<=n}
        for suffix,k in [('.pt','weights'),('.npz','raw'),('-updates.npz','log')]:
            assert digest(out/(name+suffix))==info[k]
        updates = np.load(out/(name+'-updates.npz'))
        assert updates['log'].shape==(n,7) and np.isfinite(updates['log']).all()
        np.testing.assert_array_equal(updates['starts'],starts[:n])
        steps = np.arange(1,n+1)
        alpha = np.ones(n) if name=='Sign' else np.minimum(steps/1e4,1)
        np.testing.assert_array_equal(updates['ramp'],alpha.astype('f4'))
        rate = np.where(steps<=1000,steps/1000,.55+.45*np.cos(np.pi*(steps-1000)/39000))
        np.testing.assert_allclose(updates['rates'],.00015*rate,rtol=1e-6,atol=0)
        raw = np.load(out/(name+'.npz'))
        x = raw['root'].view('<f2')
        wire = raw['wire']
        assert wire.shape==(2048,64*size) and np.isfinite(x).all()
        assert np.array_equal(pack_reference(x,size),wire)
        np.testing.assert_array_equal(raw['donor'],np.roll(raw['pred'],1024,axis=0))
        assert raw['replaced'].shape==(2,2048,64)
        a = result['arms'][name]
        assert a==measure(ids,raw)
        wins[name] = 1-np.count_nonzero(raw['pred']!=ids,axis=1)/64
        total = wins[name].mean()
        assert total==a['acc'] and (wins[name]==1).mean()==a['exact']
        assert a['unique']==len(set(map(bytes,wire)))
        if size==1 and total>=.9 and ref['root16']['acc']-total<=.05 and total-a['shuffle']>=.3:
            passes.append(name)
    assert result['paired']==interval(wins['Ramp']-wins['Sign'])
    assert result['decision']==('success' if passes else 'negative')
    print('F270 CPU recount passed',passes)


if __name__=='__main__':
    assert __debug__
    recount(*map(Path,sys.argv[1:]))
