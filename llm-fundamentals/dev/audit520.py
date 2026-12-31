"""F520. CPU checks of training support, negative choice, ranking and decision."""
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load
from audit444 import walk

eq = np.testing.assert_array_equal


def negatives(out,f257,f441,score):
    text = np.memmap(f257/'train.bin',dtype='<u2',mode='r')
    with np.load(f441/'pairs.npz') as vocab:
        pairs,labels,complete = [vocab[k] for k in ('pairs','labels','complete')]
    r = dict(np.load(out/'mining.npz'))
    assert pairs.shape==(135168,2) and pairs.min()-24>=15_000_000 and pairs.max()+1<300_000_000
    eq(r['target'],labels[text[pairs[:131072,1]]])
    segment = text[300_000_000:310_000_000]
    good = (labels[segment[:-1]]!=0)&complete[segment[1:]]
    good[:24] = False
    good[-23:] = False
    eq(r['offset'],np.flatnonzero(good)+300_000_000)
    eq(r['spelling'],labels[text[r['offset']]])
    rng = np.random.default_rng(5201)
    for epoch in np.split(r['order'],2):
        eq(epoch.ravel(),rng.permutation(131072))
    cand = np.stack([rng.choice(len(r['offset']),512,replace=False) for _ in range(2048)])
    eq(cand,r['draws'])
    rand = rng.integers(512,size=(2048,128))
    eq(r['Random'],cand[np.arange(2048)[:,None],rand])
    info = score['mining']
    assert info['comparisons']==134217728 and info['queries']==len(r['h'])==131072
    assert info['keys']==len(r['k'])==len(r['offset'])
    for arm in ('Random','Hard'):
        ids = r[arm]
        assert int((r['spelling'][ids]==r['target'][r['order']]).sum())==info[arm]['same']
        assert len(np.unique(ids))==info[arm]['unique']
        assert float(r[arm+'_cos'].mean())==info[arm]['cosine']
    for i,allowed in enumerate(cand):
        q = r['h'][r['order'][i]]
        z = q@r['k'][allowed].T
        for arm in ('Random','Hard'):
            pick = r[arm][i]
            assert np.isin(pick,allowed).all()
            got = (q*r['k'][pick]).sum(1)
            assert np.max(abs(got-r[arm+'_cos'][i]))<2.e-6
            if arm=='Hard':
                assert np.max(abs(got-z.max(1)))<2.e-6
    print('recounted all extra candidates')


def logs(out,score):
    for name,entry in score['training'].items():
        path = out/(name+'.npz')
        assert digest(path)==entry['log']
        with np.load(path) as f:
            eq(f['validation'],entry['validation'])
            assert min(entry['validation'])>=.05 and float(f['seconds'])==entry['seconds']
            z = f['history']
            assert z.shape==(2048,2) and np.isfinite(z).all() and np.min(z)>0
            t = np.arange(1,2049)
            rate = .0001*np.minimum(1,t/64)*(.55+.45*np.cos(np.pi*np.maximum(t-64,0)/1984))
            np.testing.assert_allclose(rate,f['rates'],atol=1.e-11)
        assert entry['weights']==[digest(out/f'{name}-{step}.pt') for step in (512,2048)]


def recount(out,f452,f514,score):
    a = dict(np.load(out/'outputs.npz'))
    with np.load(f452/'outputs.npz') as old:
        for key in ('cue','insert'):
            eq(old[key],a[key])
        for key in ('positions','borders'):
            eq(old['Gap16384_'+key],a[key])
        eq(old['Gap16384_exact'],a['Base_Scan'][:,0])
        eq(old['Gap16384_tree'],a['Base_Group'][:,0])
    s = np.load(f514/'outputs.npz')['True128_scores']
    eq((s[:,0,0]>s[:,0,1])&(s[:,1,1]>s[:,1,0]),a['oracle'])
    assert a['oracle'].sum()==297
    hits = {}
    for arm in ('Base','Random','Hard'):
        v = {k[len(arm)+1:]:x for k,x in a.items() if k.startswith(arm+'_')}
        for i,(l,r) in enumerate(zip(a['borders'],a['borders'][1:])):
            k = v['keys'][l:r]
            q = v['queries'][i]
            assert np.max(abs(k@q-v['remote'][l:r]))<2.e-6
            eq(v['Scan'][i],np.argsort(-v['remote'][l:r],kind='stable')[:8]+l)
            ix,cost = walk(k,q,'Group',0)
            eq(v['Group'][i],l+ix)
            assert cost==v['work'][i]
        for method in ('Scan','Group'):
            p = a['positions'][v[method]]
            ok = (p>>3)==(a['cue'][:,None]>>3)
            hit = ok[:,0]
            extra = p[:,0]-a['insert']
            missed = (~hit)&(extra>=0)&(extra<15360)
            hits[arm,method] = hit.astype(int)
            work = 245130 if method=='Scan' else v['work'].sum()
            assert score['summary'][method][arm]==dict(hits=hit.sum(),eight=ok.any(1).sum(),
                    oracle=(hit&a['oracle']).sum(),oracle8=(ok.any(1)&a['oracle']).sum(),
                    exact=(a['cue']==p[:,0]).sum(),prefix=384-hit.sum()-missed.sum(),
                    filler=missed.sum(),work=work)
        print('recounted',arm)
    ids = np.random.default_rng(5202).integers(384,size=(5000,384))
    for method in ('Scan','Group'):
        for ref in ('Random','Base'):
            delta = hits['Hard',method]-hits[ref,method]
            bounds = np.percentile(delta[ids].sum(1),[2.5,97.5])
            eq(score['gains'][method][ref],[sum(delta),*bounds])
    changes = np.array(list(score['gains']['Scan'].values()))
    status = 'negative' if (changes[:,0]<12).any() else 'inconclusive' if (changes[:,1]<=0).any() else 'success'
    assert status==score['decision']
    print('F520 audit passed',status)


def main(out,f257,cache,f228,f242,f441,f452,f514):
    score = load(out/'verified.json')
    assert score==load(out/'scores.json') and score['setup']==digest(out/'setup.json')
    assert score['raw']==digest(out/'outputs.npz') and score['mined']==digest(out/'mining.npz')
    setup = load(out/'setup.json')
    for name,path in zip(('f257','f228','f242','f441','f452','f514'),(f257,f228,f242,f441,f452,f514)):
        assert setup[name]==digest(path/'verified.json')
    negatives(out,f257,f441,score)
    logs(out,score)
    recount(out,f452,f514,score)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
