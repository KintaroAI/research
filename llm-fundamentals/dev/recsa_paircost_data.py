"""F583. Keep all F571, F561 and F578 anchors outside the serving path."""
import numpy as np
from recsa_utility_data import archive
from subword_common import HERE,load,digest
import recsa_pairclue as experiment
import recsa_pairstop_data as release
from recsa_doublebank_data import keys,indexes

SPEC = HERE.parent/'tasks/00571-recsa-paircost.json'
PIN = '630d4a26fcd473033c7de25d96989a7129c5746c68b8f98a5d94a6362d53dcd4'
MODULES = ('recsa_paircost','recsa_paircost_index','recsa_paircost_data','recsa_paircost_time',
           'test_recsa_paircost','audit583','recsa_liverank_select','recsa_stream_bench',
           'recsa_mixcost_index','recsa_fastpost_index')
CPP = ('recsa_fastpost','recsa_mixcost','recsa_pairstop','recsa_paircost')
eq = np.testing.assert_array_equal


def pins(root,paths):
    for n,slug,sha in ((571,'pairclue',release.PIN),(578,'pairstop',PIN)):
        p = paths[n] = root/f'exp_{n:05d}'/('001_'+slug)
        assert digest(p/'verified.json')==digest(p/'scores.json')==sha
        s = load(p/'verified.json')
        assert s['setup']==digest(p/'setup.json') and s['decision']=='success'
    assert digest(p/'lookup.npz')==s['raw']
    assert load(p/'setup.json')['archives']['571']==release.PIN
    for k,h in load(p/'setup.json')['code'].items():
        assert digest(HERE/k)==h


def setup(root):
    cfg,paths,models,count,pilot,ranker,panel,df = experiment.bind(root)
    pins(root,paths)
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    bound = load(paths[571]/'setup.json')
    assert all(bound[k]==v for k,v in cfg.items())
    cfg.update(spec_sha256=digest(SPEC),native={k:digest(HERE/(k+'.cpp')) for k in CPP})
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in MODULES})
    cfg['archives'].update({'571':release.PIN,'578':PIN})
    return cfg,paths,models,count,ranker,panel,df


def samples():
    rng = np.random.default_rng(5831)
    return np.stack([np.r_[rng.choice(3072,32,replace=False),3072+rng.choice(3072,32,replace=False)]
                     for _ in range(2)])


def references(paths,b):
    fields = [k+'_'+v for k in ('Sample','Mix','Wide') for v in ('ids','features','choice','values')]
    ref = archive(paths[561],f'search{b}','Tree','Tree_leaves','Even','Even_leaves',
        'RareKeys','RareKeys_work','Sample','Sample_work','Lex','Lex_work',*fields)
    ref.update(archive(paths[571],f'search{b}','Half','Half_work','Half_visits',
        'Half_ids','Half_features','Half_choice','Half_values'))
    ref.update(archive(paths[561],f'read{b}','Sample_cost','Mix_cost','Wide_cost'))
    ref.update(archive(paths[571],f'read{b}','Half_cost'))
    with np.load(paths[578]/'lookup.npz') as z:
        for name in ('Original','Both'):
            ref[name+'_bill'] = z[name][b]
        eq(ref['Half_choice'],z['selected'][b])
        eq(ref['Half_ids'],z['finalists'][b])
    common = archive(paths[561],'common','recent','queries')
    ref.update(Recent_cost=common['recent'],v=common['queries'],sample=samples()[b])
    return ref


def compare(z,ref,arm,idx):
    policy = 'Half' if arm=='Original' else arm
    if arm!='Recent':
        tree = 'Even' if arm=='Wide' else 'Tree'
        lit = dict(Mix='Lex',Wide='RareKeys').get(policy,policy)
        for k,v in dict(v='v',top=tree,visited=tree+'_leaves',literal=lit,work=lit+'_work',
                        ids=policy+'_ids',features=policy+'_features',choice=policy+'_choice').items():
            eq(z[k],ref[v][idx])
        expected = [1278,192] if arm=='Wide' else [642,87]
        eq(z['beam'],np.tile(expected,(len(z['v']),1)))
        np.testing.assert_allclose(z['scores'],ref[policy+'_values'][idx],atol=2.e-11,rtol=0)
        if policy=='Half':
            eq(z['post'],ref['Half_visits'][idx])
            eq(z['bill'],ref[('Both' if arm=='Half' else arm)+'_bill'][idx])
    expected = ref[policy+'_cost'][idx]
    np.testing.assert_allclose(z['cost'],expected,atol=2.e-11,rtol=0)
    return float(abs(z['cost']-expected).max())
