"""Independent F335 CPU checks on the training schedule, logs, saved messages and decision."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

import audit279
import audit324
from audit257 import digest,load

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00323-subword-multistep.json'


def source(out,f257,f279,f314,f324):
    prior,r = audit324.inputs(f324,f257,f279,f314)
    cfg = load(out/'setup.json')
    run = load(out/'verified.json')
    assert run==load(out/'scores.json') and run['setup']==digest(out/'setup.json')
    assert cfg['spec_sha256']==digest(SPEC) and cfg['f324']==digest(f324/'verified.json')
    for key in ('device','torch','numpy','f257','f279','f314','initial','starts','rates','draws','archive'):
        assert cfg[key]==prior[key]
    for module,checksum in cfg['code'].items():
        assert checksum==digest(HERE/(module+'.py'))
    spec = load(SPEC)
    assert spec['plan_sha256']==digest(SPEC.with_suffix('.md'))
    gates = spec['input']+spec['control']+spec['measurement']
    for rule,row in zip(gates,cfg['observations'],strict=True):
        assert rule['group']==row['group'] and rule['metric']==row['metric']
        assert rule['op']=='==' and row['value']==rule['limit']==0
        assert row['count']>=rule['min_count']
    tests = cfg['checks']
    assert set(tests['delta'])=={str(x)+str(y) for x in range(6) for y in range(x)}
    assert all(0<=x<=.0004 for x in tests['delta'].values())
    assert abs(np.diff(tests['original_and_swapped'])[0])>1e-6
    assert 0<=tests['bits_error']<=1e-5 and 0<=load(out/'agreement.json')['bits_error']<=1e-5
    assert cfg['share']==.5
    point = lambda k:r['arms'][k]['levels'][5]['clean']['acc']
    name = 'Plain' if point('Plain')>=point('Random') else 'Random'
    assert name==run['reference']==cfg['reference'] and r['decision']!='inconclusive'
    assert all(t['steps']==60000 and t['reason']=='complete' for t in r['training'].values())
    assert r['training'][name]['weights']==digest(f324/name/'Mean.pt')
    assert r['training'][name]['log']==digest(f324/name/'updates.npz')
    assert run['arms'][name]==r['arms'][name] and set(run['arms'])=={name,'Multi'}
    return run,r,cfg


def loss_check(log):
    # Expand mean losses for widths 1,2,3,4,5 to five direct and ten longer targets.
    assert log.shape[1]==13 and np.isfinite(log).all() and log[:,1].min()>0
    assert log[:,2:8].min()>=0 and log[:,8:].min()>-.002 and log[:,8:].max()<2.002
    far = np.repeat(log[:,9:], [4,3,2,1], axis=1)
    expected = log[:,2:8].mean(1)+.25*log[:,8]+.25*far.mean(1)
    np.testing.assert_allclose(log[:,0],expected,rtol=1e-6,atol=1e-6)


def training(out,f257,f324,run,r,cfg):
    src = np.fromfile(f257/'train.bin',dtype='<u2')
    starts = np.random.default_rng(2791).integers(0,len(src)-255,size=480000)
    assert sha256(starts).hexdigest()==cfg['starts']
    assert audit324.replay_inputs(src,starts)==cfg['draws']
    name = cfg['reference']
    info = run['training']
    assert info['log']==digest(out/'updates.npz') and info['weights']==digest(out/'Mean.pt')
    n = info['steps']
    assert 1000<=n<=60000 and n%1000==0
    ids = np.fromfile(f257/'validation.bin',dtype='<u2')
    val = np.stack([ids[i:i+256] for i in range(0,64*1536,1536)])
    with np.load(out/'updates.npz') as z,np.load(f324/name/'updates.npz') as ref:
        assert sha256(ref['rates']).hexdigest()==cfg['rates']
        np.testing.assert_array_equal(z['rates'],ref['rates'][:n])
        np.testing.assert_array_equal(z['starts'],ref['starts'][:n])
        np.testing.assert_array_equal(z['starts'],np.arange(8*n).reshape(n,8))
        np.testing.assert_array_equal(z['0'],ref['0'])
        assert z['log'].shape==(n,13)
        loss_check(z['log'])
        clock = z['timings']
        assert len(clock)==n//1000 and np.all(np.diff(clock)>0)
        assert 0<clock[0]<=clock[-1]<=info['seconds'] and np.all(clock[:-1]<4200)
        h = info['history']
        assert h['0']==r['training'][name]['history']['0']
        assert set(h)=={str(i) for i in (0,500,2000,5000,10000,20000,30000,40000,50000,60000,n) if i<=n}
        for k,prediction in h.items():
            assert prediction==audit279.validation(z[k],val)
            reason = audit279.stop(h,int(k),int(k)==n<60000 and clock[-1]>=4200)
            assert reason==(info['reason'] if int(k)==n else 'complete')
        assert n==60000 or info['reason']!='complete'


def contrasts(before,after,ids,paired):
    n = len(ids)
    samples = np.random.default_rng(2791).choice(n,size=(5000,n))
    assert set(paired)=={k+str(w) for k in ('token','exact','whole') for w in audit279.SIZES}
    for d,w in enumerate(audit279.SIZES):
        delta = {}
        for k,reader in enumerate((before,after)):
            missed = (reader[d]!=ids).reshape(-1,w).sum(1).reshape(n,-1)
            delta[k] = dict(token=1-missed.sum(1)/256,
                            exact=(missed==0).mean(1),
                            whole=(missed.sum(1)==0).astype(float))
        for metric in delta[0]:
            values = delta[1][metric]-delta[0][metric]
            expected = np.percentile(values[samples].mean(1),[2.5,97.5])
            check = paired[metric+str(w)]
            assert check['estimate']==values.mean()
            np.testing.assert_allclose(check['ci95'],expected,rtol=0,atol=1e-12)


def audit(out,f257,f279,f314,f324):
    run,r,cfg = source(out,f257,f279,f314,f324)
    training(out,f257,f324,run,r,cfg)
    src = np.fromfile(f257/'report.bin',dtype='<u2')
    ids = np.stack([src[i:i+256] for i in range(0,512*3072,3072)])
    assert len(np.unique(ids,axis=0))==512
    top = audit279.frequent(f257)
    common = np.isin(ids,top)
    assert min(common.sum(),(~common).sum())>=30000
    name = cfg['reference']
    rates,answers = {},{}
    for label in ('Start',name,'Multi'):
        folder = out if label=='Multi' else f324
        path = folder/(label+'.npz')
        assert digest(path)==(run['raw'] if label=='Multi' else r['raw'][label])
        arm = (run if label=='Multi' else r)['arms'][label]
        with np.load(path) as z:
            rec = dict(z)
        np.testing.assert_array_equal(rec['ids'],ids)
        rates[label] = audit279.recount(rec,arm)
        answers[label] = rec['pred'][:,0].copy()
        assert audit279.measure(rec,top)==arm
        for d,q in enumerate(arm['levels']):
            hits = answers[label][d]==ids
            assert hits[common].mean()==q['clean']['top100']
            assert hits[~common].mean()==q['clean']['tail']
            assert hits.all(1).mean()==q['clean']['block']
        del rec
    pair = lambda d:dict(Copied=d['Start'],Trained=d['Multi'])
    bench = dict(**run['benchmark'],training=run['training'],
                 arms=dict(Copied=r['arms']['Start'],Trained=run['arms']['Multi']))
    audit279.independent(bench,pair(answers),pair(rates),ids,top[0])
    contrasts(answers[name],answers['Multi'],ids,run['paired'])
    advantage = [v['clean']['acc']-v['shuffle']['acc'] for v in run['arms']['Multi']['levels']]
    criteria = dict(gain=(rates['Multi'][5]-rates[name][5]).mean()>=.02,
                    positive=run['paired']['token256']['ci95'][0]>0,
                    retain=rates['Multi'][3].mean()>=.95,
                    isolation=min(advantage)>=.30)
    assert run['checks']==criteria
    expected = 'success' if all(criteria.values()) else 'negative'
    if run['training']['steps']<60000:
        expected = 'inconclusive'
    assert run['decision']==expected
    print('F335 independent CPU recount passed',expected)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==6
    audit(*map(Path,sys.argv[1:]))
