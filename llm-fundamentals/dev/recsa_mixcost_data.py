"""F565. Recover F555 candidate features and reference outcome costs for every assignment."""
import numpy as np

import recsa_liverank_data as prior
from recsa_mixcost_index import CPP
from recsa_utility_data import archive
from subword_common import HERE,load,digest

SPEC=HERE.parent/'tasks/00553-recsa-mixcost.json'
PINS={555:'c4281a61bbbf23b9d30c86f15346276c46dbef5218ce388bb7633120604ba582',
      557:'63a014502c1d60fa490708ceca015a115d63094f14a87e4dd094f19c551b3070'}
MODULES=('recsa_mixcost','recsa_mixcost_index','recsa_mixcost_data','recsa_mixcost_timing',
         'test_recsa_mixcost','audit565')
MODES=('Tree','Even','Lex','RareKeys','Mix','Wide','Exact')
eq=np.testing.assert_array_equal


def bind(root):
    cfg,paths=prior.bind(root)
    for n,suffix in [(555,'blendlist'),(557,'liverank')]:
        p=paths[n]=root/f'exp_{n:05d}/001_{suffix}'
        result=load(p/'verified.json')
        assert digest(p/'verified.json')==PINS[n] and result==load(p/'scores.json')
        assert result['setup']==digest(p/'setup.json') and result['decision']=='success'
        setup=load(p/'setup.json')
        for name,h in setup['code'].items():
            assert digest(HERE/(name+'.py'))==h
            cfg['code'][name]=h
        assert setup['checkpoint']==cfg['checkpoint'] and setup['archives']['553']==cfg['archives']['553']
        cfg['archives'][str(n)]=PINS[n]
    assert cfg['cpp']==setup['cpp']
    cfg.update(mix_cpp=digest(CPP),spec_sha256=digest(SPEC))
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in MODULES})
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    return cfg,paths


def banks(paths,source):
    known=archive(paths[555],'search')
    earlier=archive(paths[553],'selection')
    costs={k:archive(paths[555],k,'cost')['cost'] for k in MODES if k not in ('RareKeys','Even')}
    for name in ('RareKeys','Even'):
        costs[name]=archive(paths[553],name,'Found_Shared_cost')['Found_Shared_cost']
    for b,a in enumerate(source):
        z={k[2:]:v for k,v in known.items() if k.startswith(str(b)+'_')}
        for k in ('Even','RareKeys'):
            for old,field in [('features','features'),('score','values'),('ids','ids'),('Found','choice')]:
                ref=earlier[f'{k}_{b}_{old}']
                eq(z.setdefault(k+'_'+field,ref),ref)
        z['full_visited']=archive(paths[542],f'b{b}-routes','visited')['visited']
        z['full_work']=a['known']['work']
        z['cost']={k:v[b*3072:(b+1)*3072] for k,v in costs.items()}
        z['cost']['Recent']=a['ref']['Recent']
        eq(z['RareKeys_ids'],a['known']['pool'])
        prior_live=archive(paths[557],'542'+str(b),'Recomputed','Recomputed-Shared')
        eq(z['RareKeys_choice'],prior_live['Recomputed'])
        np.testing.assert_allclose(z['cost']['RareKeys'],prior_live['Recomputed-Shared'],rtol=0,atol=2.e-11)
        a['reference']=z
    return source


def setup(root):
    cfg,paths=bind(root)
    setup,models,ranker,panels=prior.setup(root)
    cfg.update({k:setup[k] for k in ('torch','numpy','device','frozen')})
    assert cfg['frozen']==load(paths[557]/'setup.json')['frozen']
    return cfg,models,ranker,banks(paths,panels['542'])
