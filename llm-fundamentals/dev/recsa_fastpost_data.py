"""F550. Pin exactly the passages, questions and answers used by F546 and F549."""
import numpy as np

from recsa_utility_data import archive
from recsa_calibration_data import restore
import recsa_repeatread_data as prior
from subword_common import HERE,digest,load

SPEC = HERE.parent/'tasks/00538-recsa-fastpost.json'
PIN = '96b4e297e705d1acb0ba85e87cacaecfa7f628ebc9ca9e91afb10199a1561320'
MODULES = ('recsa_fastpost','recsa_fastpost_data','recsa_fastpost_index','recsa_fastpost_time',
           'test_recsa_fastpost','audit550')
PANELS = ('478','542')
eq = np.testing.assert_array_equal


def bind(root):
    cfg,paths,_ = prior.bind(root)
    p = paths[549] = root/'exp_00549/001_repeatread'
    assert digest(p/'verified.json') == PIN
    r = load(p/'verified.json')
    assert r == load(p/'scores.json') and r['setup'] == digest(p/'setup.json')
    for k,h in load(p/'setup.json')['code'].items():
        assert digest(HERE/(k+'.py')) == h
    assert digest(SPEC.with_suffix('.md')) == load(SPEC)['plan_sha256']
    cfg['spec_sha256'] = digest(SPEC)
    cfg['archives']['549'] = PIN
    cfg['cpp'] = digest(HERE/'recsa_fastpost.cpp')
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in MODULES})
    return cfg,paths


def sample(name):
    rng = np.random.default_rng(5461 if name=='478' else 5501)
    return np.stack([rng.choice(3072,64,replace=False) for i in range(2)])


def panel(paths,name):
    p = paths[int(name)]
    if name == '478':
        source,order = archive(p,'sources'),None
        forecasts,tag = paths[546],''
        assert digest(forecasts/'timings.json') == load(forecasts/'verified.json')['time_sha']
        eq(sample(name),load(forecasts/'timings.json')['sample'])
    else:
        source,order = restore(p,load(p/'setup.json'))
        forecasts,tag = paths[549],'RareKeys-'
    full = np.r_[source['active'][:,:128],source['fill']]
    results = []
    refs = {k:archive(forecasts,tag+k,'cost')['cost'] for k in ('Shared','Pointer','Recent','Three')}
    condition = []
    for b,bank in enumerate(source['bank']):
        assert len(set(bank)) == len(bank) == 49152
        ids = source['ask'][b] if order is None else order
        eq(np.sort(ids),np.arange(3072))
        condition.append(np.isin(np.arange(3072),bank))
        if name=='478':
            data = archive(p,f'b{b}-keys','v','key')
            evidence = archive(p,f'b{b}-search','pool','scores','work')
            expected = archive(p,f'b{b}-RareKeys','final')['final']
        else:
            data = archive(p,f'b{b}-routes')
            expected = data['RareKeys']
            evidence = {k:data[k] for k in ('pool','work')}
        x = full[bank]
        examples = source['active'][ids]
        q,y = examples[:,224:320],examples[:,320:]
        cost = {k:v[b*3072:(b+1)*3072] for k,v in refs.items()}
        assert q.shape == (3072,96) and y.shape == (3072,32)
        assert expected.shape == (3072,2) and np.all(expected[:,0]!=expected[:,1])
        results.append(dict(x=x,key=data['key'],v=data['v'],q=q,y=y,final=expected,
                            ref=cost,known=evidence,sample=sample(name)[b]))
    eq(condition[0],~condition[1])
    assert condition[0].sum() == 1536
    return results


def setup(root):
    cfg,paths = bind(root)
    info,_,models,_ = prior.old.setup(root)
    cfg.update({k:info[k] for k in ('torch','numpy','device','frozen')})
    return cfg,models,{k:panel(paths,k) for k in PANELS}
