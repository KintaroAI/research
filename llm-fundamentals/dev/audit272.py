"""F272. Decode independent byte fields, controls and recurrent assignments on CPU."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from audit257 import load,digest


def inverse(w):
    assert w.ndim==2 and w.shape[1]==12 and w.dtype==np.uint8
    x = w.astype('i8').reshape(len(w),4,3) @ [1,256,65536]
    return np.stack((x%4096,x//4096),axis=1)


def stop(h):
    return (all(h[i][0]['acc']<.70 for i in ['5000','10000']) or
            all(h[i][1]['acc']-h[i][1]['donor']<.05 for i in ['5000','10000']))


def decision(levels):
    if levels[0]['acc']<.85 or max(q['top'] for q in levels)>.05:
        return 'negative'
    for d in (1,2,3):
        q = levels[d]
        if q['acc']<max(q['copy']+.05,q['donor']+.1,q['default']+.01):
            return 'negative'
        pair = q['expand'][str(d-1)]
        if pair['symbol']<pair['mode']+.02:
            return 'negative'
    return 'success'


def perplexity(v):
    counts = np.bincount(v)
    prob = counts[counts>0]/len(v)
    return float(np.exp(-np.dot(prob,np.log(prob))))


def compare(pred,original,table):
    assert original.shape==pred.shape and len(pred)%2==0
    correct = pred==original
    modes = [np.bincount(v).max() for v in original.reshape(-1,16).T]
    defaults = sum(modes)/original.size
    copy = .5+.5*(original[::2]==original[1::2]).mean()
    # Each lookup returns a unit chunk. The two slots each use four chunks.
    cos = 0.
    for j in range(4):
        x = table[original[:,:,j],j].astype('f8')
        y = table[pred[:,:,j],j].astype('f8')
        cos += np.sum(x*y,-1).mean()/4
    return dict(symbol=float(correct.mean()),whole=float(correct.all((1,2)).mean()),
                both=float(correct.reshape(-1,16).all(1).mean()),cosine=round(float(cos),9),
                mode=float(defaults),copy=float(copy))


def measure(raw,common):
    ids = raw['ids']
    levels = []
    for d in range(4):
        pred = raw['pred'][d]
        hit = pred==ids
        wire = raw[f'wire{d}']
        counts = Counter(map(bytes,wire))
        symbols = inverse(wire)
        usage = [perplexity(v) for v in symbols.reshape(-1,8).T]
        child = {str(j):compare(inverse(raw[f'down{d}{j}']),inverse(raw[f'wire{j}']),raw['table'])
                 for j in range(d)}
        target = ids.reshape(-1,1<<d,8)
        leaves = raw['pred'][0].reshape(target.shape)
        copy = (leaves[:,:,None,:]==target[:,None,:,:]).mean()
        default = ((leaves==target).mean()+((1<<d)-1)*(target==common).mean())/(1<<d)
        levels.append(dict(acc=float(hit.mean()),exact=float(hit.reshape(-1,8<<d).all(1).mean()),
                      leaf=float(hit.reshape(-1,8).all(1).mean()),bits=float(raw['loss'][d].mean()),
                      donor=float((raw['donor'][d]==ids).mean()),copy=float(copy),default=float(default),
                      unique=len(counts),top=max(counts.values())/len(symbols),usage=usage,expand=child))
    return levels


def audit(out,f257,f264):
    setup = load(out/'setup.json')
    result = load(out/'verified.json')
    assert result==load(out/'scores.json') and result['setup']==digest(out/'setup.json')
    here = Path(__file__).parent
    spec = here.parent/'tasks/00260-subword-categorical.json'
    assert digest(spec)==setup['spec_sha256'] and load(spec)['plan_sha256']==digest(spec.with_suffix('.md'))
    for k,v in setup['code'].items():
        assert digest(here/(k+'.py'))==v
    assert all(row['value']==0 for row in setup['observations'])
    for source,key in [(f257,'f257'),(f264,'f264')]:
        assert digest(source/'verified.json')==setup[key]
    assert digest(f264/'G4.pt')==load(f264/'verified.json')['updates']['G4']['weights']
    assert digest(out/'results.npz')==result['raw']
    assert load(out/'agreement.json')['loss']<=1e-5
    info = result['training']
    assert digest(out/'terminal.pt')==info['weights'] and digest(out/'updates.npz')==info['log']
    train = np.memmap(f257/'train.bin',mode='r',dtype='<u2')
    common = int(np.bincount(train).argmax())
    assert setup['common']==common
    n = info['steps']
    assert n==(10000 if stop(info['history']) else 30000)
    logged = np.load(out/'updates.npz')
    assert logged['log'].shape==(n,8) and np.isfinite(logged['log']).all()
    ix = np.random.default_rng(2721).integers(len(train)-63,size=(30000,32))
    assert sha256(ix).hexdigest()==setup['starts']
    np.testing.assert_array_equal(ix[:n],logged['starts'])
    k = np.arange(1,n+1)
    rate = np.where(k<=1000,k/1000,.55+.45*np.cos(np.pi*(k-1000)/29000))*.00015
    np.testing.assert_allclose(rate,logged['rates'],rtol=1e-6,atol=0.)
    raw = dict(np.load(out/'results.npz'))
    ids = np.fromfile(f257/'report.bin',dtype='<u2')[np.arange(2048)[:,None]*768+np.arange(64)]
    assert np.array_equal(raw['ids'],ids)
    assert raw['table'].shape==(4096,4,64)
    np.testing.assert_allclose(np.linalg.norm(raw['table'],axis=2),1.,atol=1e-6)
    assert raw['loss'].shape==(4,2048,64) and np.isfinite(raw['loss']).all()
    assert result['levels']==measure(raw,common)
    ok = True
    for d,q in enumerate(result['levels']):
        table = raw[f'wire{d}']
        assert len(table)==16384>>d
        hits = raw['pred'][d]==ids
        assert hits.sum()==q['acc']*ids.size
        assert q['unique']==np.unique(table,axis=0).shape[0]
        np.testing.assert_array_equal(raw['donor'][d],np.roll(raw['pred'][d],1024,axis=0))
        m = 1<<d
        t = ids.reshape(-1,m,8)
        leaf = raw['pred'][0].reshape(t.shape)
        copied = np.mean([(leaf[:,i,None,:]==t).mean() for i in range(m)])
        guesses = []
        for j in range(m):
            f = np.full_like(t,common)
            f[:,j] = leaf[:,j]
            guesses.append((f==t).mean())
        assert abs(np.mean(guesses)-q['default'])<1e-12 and copied==q['copy']
        ok &= q['top']<=.05
        if d:
            ok &= (q['acc']-q['donor']>=.10 and q['acc']-copied>=.05 and
                   q['acc']-q['default']>=.01)
        else:
            ok &= q['acc']>=.85
        for j in range(d):
            record = q['expand'][str(j)]
            w,z = raw[f'wire{j}'],raw[f'down{d}{j}']
            assert record['whole']==(w==z).all(1).mean()
            a,b = [np.unpackbits(x,axis=-1,bitorder='little').reshape(-1,12) for x in [w,z]]
            assert record['symbol']==(a==b).all(1).mean()
            if j==d-1:
                ok &= record['symbol']-record['mode']>=.02
    assert result['decision']==('success' if ok else 'negative')
    print('F272 CPU recount',result['decision'])


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))
