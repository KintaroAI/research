"""F324. Independent CPU reconstruction of replacement inputs, scores and comparisons."""
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np

import audit279
from audit257 import digest,load


HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00312-subword-deepcopy.json'
ARMS = ('Plain','Random')


def replay_inputs(source,starts):
    """Regenerate F324 from absolute offsets, sorting all scores within each quarter."""
    natural = sha256()
    edited = sha256()
    positions = sha256()
    values = sha256()
    changed = 0
    counts = np.zeros(10000,dtype='i8')
    order = np.random.default_rng(3241)
    # uint16 bounded sampling can discard a partial word at an API call boundary.
    sample = np.random.default_rng(3242).integers(10000,size=(len(starts),32),dtype='<u2')
    for first in range(0,len(starts),1024):
        rows = starts[first:first+1024]
        a = source[rows[:,None]+np.arange(256)]
        natural.update(a)
        chunks = a.reshape(-1,64)
        ranks = order.random(chunks.shape)
        pos = np.sort(ranks.argsort(axis=1)[:,:8],axis=1).astype('u1')
        positions.update(pos)
        new = sample[first:first+len(rows)].reshape(-1,8)
        values.update(new)
        counts += np.bincount(new.ravel(),minlength=10000)
        changed += np.count_nonzero(np.take_along_axis(chunks,pos,axis=1)!=new)
        np.put_along_axis(chunks,pos,new,axis=1)
        edited.update(a)
    return dict(positions=positions.hexdigest(),values=values.hexdigest(),
                rows=dict(Plain=natural.hexdigest(),Random=edited.hexdigest()),
                added=int(counts.sum()),changed=int(changed),least=int(counts.min()),most=int(counts.max()))


def inputs(out,f257,f279,f314):
    r = load(out/'verified.json')
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    s = load(out/'setup.json')
    assert '4090' in s['device'] and s['spec_sha256']==digest(SPEC)
    spec = load(SPEC)
    assert spec['plan_sha256']==digest(SPEC.with_suffix('.md'))
    for key in s['code']:
        assert digest(HERE/(key+'.py'))==s['code'][key]
    for gate,x in zip(spec['input']+spec['control']+spec['measurement'],s['observations'],strict=True):
        assert gate['group']==x['group'] and x['count']>=gate['min_count']
        assert gate['op']=='==' and gate['metric']==x['metric'] and gate['limit']==x['value']==0
    for path,key in ((f257,'f257'),(f279,'f279'),(f314,'f314')):
        old = load(path/'verified.json')
        assert s[key]==digest(path/'verified.json') and old==load(path/'scores.json')
        assert old['setup']==digest(path/'setup.json')
    for split,x in load(f257/'verified.json')['splits'].items():
        assert digest(f257/(split+'.bin'))==x['sha']
    baseline = load(f279/'verified.json')
    assert baseline['raw']['Trained']==digest(f279/'Trained.npz')
    assert baseline['training']['log']==digest(f279/'updates.npz')
    eight = load(f314/'verified.json')['updates']['Eight']
    assert eight['weights']==digest(f314/'Eight.pt') and eight['raw']==digest(f314/'Eight.npz')
    assert all(x==0 for x in (s['archive']['token_changes'],s['archive']['packet_changes']))
    errors = load(out/'agreement.json')
    assert set(errors)==set(r['arms'])==set(r['raw'])=={'Start',*ARMS}
    assert all(0<=v<=1e-5 for v in errors.values())
    return s,r


def schedule(out,f257,f279,s,result):
    train = np.fromfile(f257/'train.bin',dtype='<u2')
    starts = np.random.default_rng(2791).integers(0,len(train)-255,size=480000)
    assert sha256(starts).hexdigest()==s['starts']
    assert replay_inputs(train,starts)==s['draws']
    with np.load(f279/'updates.npz') as z:
        rates = z['rates']
        assert sha256(rates).hexdigest()==s['rates']
        np.testing.assert_array_equal(starts,z['starts'].ravel())
    validation = np.fromfile(f257/'validation.bin',dtype='<u2')
    val = np.stack([validation[i:i+256] for i in range(0,64*1536,1536)])
    for name in ARMS:
        info = result['training'][name]
        folder = out/name
        assert info['weights']==digest(folder/'Mean.pt') and info['log']==digest(folder/'updates.npz')
        n = info['steps']
        assert 1000<=n<=60000 and n%1000==0
        with np.load(folder/'updates.npz') as z:
            np.testing.assert_array_equal(z['starts'],np.arange(8*n).reshape(n,8))
            np.testing.assert_array_equal(z['rates'],rates[:n])
            logs = z['log']
            assert logs.shape==(n,13) and np.isfinite(logs).all() and logs[:,1].min()>0
            np.testing.assert_allclose(logs[:,0],logs[:,2:8].mean(1)+.5*logs[:,8:].mean(1),
                                       rtol=1e-6,atol=1e-6)
            clock = z['timings']
            assert len(clock)==n//1000 and np.all(np.diff(clock)>0)
            assert 0<clock[0]<=clock[-1]<=info['seconds'] and np.all(clock[:-1]<4200)
            h = info['history']
            assert set(h)=={str(i) for i in (0,500,2000,5000,10000,20000,30000,40000,50000,60000,n)
                            if i<=n}
            for k,y in h.items():
                assert y==audit279.validation(z[k],val)
                reason = audit279.stop(h,int(k),int(k)==n<60000 and clock[-1]>=4200)
                assert reason==(info['reason'] if int(k)==n else 'complete')
            assert n==60000 or info['reason']!='complete'
    assert result['training']['Random']['history']['0']==result['training']['Plain']['history']['0']


def contrasts(answers,ids,result):
    n = len(ids)
    sample = np.random.default_rng(2791).choice(n,size=(5000,n))
    paired = {}
    for label,a,b in (('','Random','Plain'),('start','Plain','F279'),('change','Random','F279')):
        for depth,width in enumerate(audit279.SIZES):
            rates = {}
            for name in (a,b):
                errors = (answers[name][depth]!=ids).reshape(-1,width).sum(1).reshape(n,-1)
                rates[name] = {'token':1-errors.sum(1)/256,'exact':(errors==0).mean(1)}
            for metric in ('token','exact'):
                delta = rates[a][metric]-rates[b][metric]
                key = label+metric+str(width)
                paired[key] = np.percentile(np.mean(delta[sample],axis=1),[2.5,97.5])
                observed = result['paired'][key]
                assert observed['estimate']==delta.mean()
                np.testing.assert_allclose(observed['ci95'],paired[key],atol=1e-12,rtol=0)
    assert set(result['paired'])==set(paired)
    return paired


def audit(out,f257,f279,f314):
    s,r = inputs(out,f257,f279,f314)
    schedule(out,f257,f279,s,r)
    stream = np.fromfile(f257/'report.bin',dtype='<u2')
    ids = np.stack([stream[i:i+256] for i in range(0,512*3072,3072)])
    assert len(np.unique(ids,axis=0))==512
    top = audit279.frequent(f257)
    common = np.isin(ids,top)
    assert min(common.sum(),(~common).sum())>=30000
    with np.load(f279/'Trained.npz') as prior:
        np.testing.assert_array_equal(prior['ids'],ids)
        answers = dict(F279=prior['pred'][:,0].copy())
    rates = {}
    for name in ('Start',*ARMS):
        path = out/(name+'.npz')
        assert digest(path)==r['raw'][name]
        with np.load(path) as z:
            record = dict(z)
        np.testing.assert_array_equal(record['ids'],ids)
        if name=='Start':
            with np.load(f314/'Eight.npz') as old:
                np.testing.assert_array_equal(old['ids'][::4],ids[:,:64])
                np.testing.assert_array_equal(old['wire3'][::4],record['wire3'][::4])
                np.testing.assert_array_equal(old['pred'][3,0,::4],record['pred'][3,0,:,:64])
                assert (record['pred'][3,0,:,:64]==ids[:,:64]).mean()==s['archive']['accuracy']>=.99
        arm = r['arms'][name]
        rates[name] = audit279.recount(record,arm)
        assert audit279.measure(record,top)==arm
        answers[name] = record['pred'][:,0].copy()
        for d,item in enumerate(arm['levels']):
            for group,mask in [('top100',common),('tail',~common)]:
                assert (answers[name][d][mask]==ids[mask]).mean()==item['clean'][group]
        del record
    for name in ARMS:
        pair = lambda data: dict(Copied=data['Start'],Trained=data[name])
        detail = dict(**r['benchmark'][name],training=r['training'][name],arms=pair(r['arms']))
        audit279.independent(detail,pair(answers),pair(rates),ids,top[0])
    intervals = contrasts(answers,ids,r)
    outcome = rates['Random']
    loss = [(x['clean']['acc']-x['shuffle']['acc']) for x in r['arms']['Random']['levels']]
    criteria = dict(positive=intervals['token256'][0]>0,
                    gain=(outcome[5]-rates['Plain'][5]).mean()>=.02,
                    retain=outcome[3].mean()>=.95,isolation=min(loss)>=.3)
    assert criteria==r['checks']
    final = 'success' if all(criteria.values()) else 'negative'
    if min(x['steps'] for x in r['training'].values())<60000:
        final = 'inconclusive'
    assert r['decision']==final
    print('F324 independent CPU recount passed',final)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==5
    audit(*map(Path,sys.argv[1:]))
