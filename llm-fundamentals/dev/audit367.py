"""F367. CPU check of exact draws, wire files, archived choices, scores and tests."""
from pathlib import Path
import sys

import numpy as np

from audit257 import digest,load
from audit266 import pack_reference as two_pack
from audit280 import pack_reference as hybrid_pack
from audit343 import recount
from audit357 import draws

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00355-subword-shortbits.json'


def check_fit(out,key,fit,rates,truth):
    assert digest(out/(key+'.pt'))==fit['weights']
    file = out/(key+'-steps.npz')
    assert digest(file)==fit['log']
    n = fit['steps']
    assert 0<n<=30000 and n%1000==0
    with np.load(file) as trace:
        log,clock = trace['loss'],trace['seconds']
        assert log.shape==(n,7) and np.isfinite(log).all() and log[:,1].min()>0
        np.testing.assert_allclose(log[:,0],log[:,2:6].mean(1)+.5*log[:,6],atol=1e-6,rtol=1e-6)
        np.testing.assert_array_equal(rates[:n],trace['rates'])
        assert clock.shape==(n//1000,) and np.all(np.diff(clock)>0)
        assert 0<clock[0]<=clock[-1]<=fit['seconds'] and np.all(clock[:-1]<1350)
        h = fit['history']
        assert set(h)=={str(k) for k in (0,500,2000,5000,10000,20000,30000,n) if k<=n}
        for i,v in h.items():
            y = trace[i]
            assert y.shape==truth.shape and y.max()<10000
            assert (truth==y).mean()==v['acc']
            assert (truth==np.concatenate(np.split(y,2)[::-1])).mean()==v['donor']
        if n>=10000 and fit['reason']!='budget':
            weak = all(h[k]['acc']<.50 for k in ('5000','10000')) or all(
                h[k]['acc']-h[k]['donor']<.25 for k in ('5000','10000'))
            assert weak==(fit['reason']=='weak')
        assert (n==30000)==(fit['reason']=='complete')
        return trace['0']


def decision(r,hits):
    draw = np.random.default_rng(3571).choice(512,size=(5000,512))
    expected = {}
    for a,b in [('Hybrid-Hybrid','Three3'),('Two-Two','Four4'),('Hybrid-Hybrid','Hybrid'),
                ('Hybrid-Hybrid','Learned'),('Two-Two','F270-Two')]:
        if a in hits:
            delta = (hits[a].sum(1)-hits[b].sum(1))/256
            interval = np.percentile(delta[draw].mean(1),[2.5,97.5])
            expected[a+'/'+b] = dict(estimate=delta.mean(),ci95=interval.tolist())
    assert r['paired']==expected
    if any(r['training'].get(k,{}).get('steps')!=30000 for k in ('Hybrid','Two')):
        assert r['decision']=='inconclusive'
        return
    checks,quality = {},{}
    for a,b,target in [('Hybrid-Hybrid','Three3',90),('Two-Two','Four4',95)]:
        n,good = hits[a].size,hits[a].sum()
        checks[a] = bool((good-hits[b].sum())*50>=n and expected[a+'/'+b]['ci95'][0]>0 and
                         (good-r['arms'][a]['shuffle']*n)*10>=3*n)
        quality[a] = bool(good*100>=n*target)
    assert r['checks']==checks and r['quality']==quality
    assert r['decision']==('success' if all(checks.values()) else 'negative')


def audit(out,f257,f266,f270,f280,f324,f357):
    s,r = load(out/'setup.json'),load(out/'verified.json')
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    assert s['spec_sha256']==digest(SPEC) and '4090' in s['device']
    spec = load(SPEC)
    assert spec['plan_sha256']==digest(SPEC.with_suffix('.md'))
    for row,fact in zip(spec['input']+spec['control']+spec['measurement'],s['observations'],strict=True):
        assert row['group']==fact['group'] and row['metric']==fact['metric']
        assert row['op']=='==' and row['limit']==fact['value']==0 and fact['count']>=row['min_count']
    for key,v in s['code'].items():
        assert digest(HERE/(key+'.py'))==v
    folders = dict(f257=f257,f266=f266,f270=f270,f280=f280,f324=f324,f357=f357)
    for name,folder in folders.items():
        stats = load(folder/'verified.json')
        assert s[name]==digest(folder/'verified.json') and stats==load(folder/'scores.json')
        assert digest(folder/'setup.json')==stats['setup']
    f = load(f257/'verified.json')
    for k,v in f['splits'].items():
        assert digest(f257/(k+'.bin'))==v['sha']
    top = np.argsort(-np.asarray(f['splits']['train']['frequencies']),kind='stable')[:100]
    cfg,rates = draws(np.fromfile(f257/'train.bin',dtype='<u2'))
    assert cfg==s['draws']==load(f357/'setup.json')['draws']
    val = np.fromfile(f257/'validation.bin',dtype='<u2',count=64*1536).reshape(64,1536)[:,:256]
    report = np.fromfile(f257/'report.bin',dtype='<u2',count=512*3072).reshape(512,3072)[:,:256]
    assert len(np.unique(report,axis=0))==512 and len(np.unique(report))==3930
    for folder,name in [(f270,'Two'),(f280,'Hybrid'),(f324,'Random')]:
        prior = load(folder/'verified.json')
        if name=='Random':
            assert digest(folder/'Random/Mean.pt')==prior['training']['Random']['weights']
            assert digest(folder/'Random.npz')==prior['raw']['Random']
            with np.load(folder/'Random.npz') as z:
                np.testing.assert_array_equal(report,z['ids'])
                assert (z['pred'][3,0]==report).mean()==s['baseline']['Hybrid'][1]==s['baseline']['Two'][1]
        else:
            info = prior['updates'][name]
            assert digest(folder/(name+'.pt'))==info['weights'] and digest(folder/(name+'.npz'))==info['raw']
    parent = load(f357/'verified.json')
    assert parent['decision']=='negative' and len(parent['training'])==3
    assert parent['literal']['bytes']==s['literal_bytes']
    for key,training in parent['training'].items():
        assert training['reason']=='complete' and training['steps']==30000
        assert digest(f357/(key+'.pt'))==training['weights']
    hits = {}
    for key in ('Three3','Four4','Hybrid','Learned'):
        for suffix in ('.bin','.npz'):
            assert digest(f357/(key+suffix))==parent['raw'][key+suffix]
        with np.load(f357/(key+'.npz')) as z:
            hits[key] = z['pred'].reshape(report.shape)==report
            assert hits[key].mean()==parent['arms'][key]['acc']
            assert z['wire'].tobytes()==(f357/(key+'.bin')).read_bytes()
    names = {k+'-'+b for k in r['training'] for b in ('Hybrid','Two')}|{'F270-Two'}
    assert set(r['arms'])==names and set(r['training'])<=set(['Hybrid','Two'])
    costs = load(out/'agreement.json')
    assert set(costs)==names and all(0<=v<=1e-5 for v in costs.values())
    expected = {k+ext for k in names for ext in ('.bin','.npz')}
    assert set(r['raw'])==expected
    for k in expected:
        assert digest(out/k)==r['raw'][k]
    for name,fit in r['training'].items():
        check_fit(out,name,fit,rates,val)
    for key,stat in r['arms'].items():
        with np.load(out/(key+'.npz')) as z:
            data = dict(z)
        label,channel = key.split('-')
        weights = f270/'Two.pt' if label=='F270' else out/(label+'.pt')
        row = stat.copy()
        source = data['root'].view('<f2').reshape(-1,2,256)
        if channel=='Hybrid':
            bits,packet = 1.5,hybrid_pack(source,'Hybrid')
        else:
            bits,packet = 2,two_pack(source,2)
        if label!='F270':
            with np.load(out/(label+'-Two.npz')) as z:
                for k in ('root','leaf','unconstrained'):
                    np.testing.assert_array_equal(z[k],data[k])
        assert row.pop('weights')==weights.stat().st_size
        assert (out/(key+'.bin')).read_bytes()==packet.tobytes()
        assert row.pop('total')==packet.nbytes+weights.stat().st_size
        scored = {k:data[k].reshape(report.shape) for k in ('pred','donor')}
        scored.update(wire=data['wire'].reshape(len(report),-1),loss=data['cost'].reshape(report.shape))
        hit = hits[key] = scored['pred']==report
        assert row.pop('exact128')==np.count_nonzero(hit.reshape(-1,128).sum(1)==128)
        high = data['unconstrained'].reshape(report.shape)==report
        assert row.pop('fp')==high.mean() and row.pop('fp_whole')==high.all(1).sum()
        swap = data['replaced']==report.reshape(-1,64)
        halves = [[block[:,:32].mean(),block[:,32:].mean()] for block in swap]
        assert row.pop('halves')==halves
        recount(scored,row,report,top,packet.reshape(len(report),-1),256,64,bits,packet.nbytes//len(report))
    decision(r,hits)
    print('F367 independent recount passed',r['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==8
    audit(*map(Path,sys.argv[1:]))
