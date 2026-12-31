"""F583. Verify all serving outputs, index sizes, stage totals and paired timing gates."""
from pathlib import Path
import sys

import numpy as np

import audit571
from audit257 import digest,load
from recsa_utility_data import archive
from subword_common import fingerprint

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00571-recsa-paircost.json'
eq = np.testing.assert_array_equal
ARMS = ('Recent','Mix','Sample','Half','Original','Wide')


def reference(paths,b):
    f = 'search'+str(b)
    known = archive(paths[561],f)
    prior = archive(paths[571],f)
    known.update({k:v for k,v in prior.items() if k=='Half' or k.startswith('Half_')})
    known.update(archive(paths[561],f'read{b}','Sample_cost','Mix_cost','Wide_cost'))
    known.update(archive(paths[571],f'read{b}','Half_cost'))
    known.update(Recent_cost=archive(paths[561],'common','recent')['recent'])
    return known


def verify(log,cfg,report,z,ref,b,indices):
    saved = log['build'][b]
    n = 98304
    assert saved['storage']==dict(text=n*256,key=n*256,table=(1<<20)*12,
        order=n*4,links=saved['profile']['links']*4,nodes=65535*256,
        weight=(n+1)*8,letters=10000,df=40000,rarity=80000)
    assert all(v>0 for v in saved['seconds'])
    eq(indices,cfg['sample'][b])
    for name in ARMS:
        base = 'Half' if name=='Original' else name
        price = ref[base+'_cost']
        actual = z[name+'_cost']
        np.testing.assert_allclose(price,actual,atol=2.e-11,rtol=0)
        assert float(abs(price-actual).max())==report['deviation'][str(b)][name]
        if name!='Recent':
            first = 'Even' if name=='Wide' else 'Tree'
            lexical = {'Mix':'Lex','Wide':'RareKeys'}.get(base,base)
            for label,key in [('top',first),('literal',lexical),('work',lexical+'_work'),
                              ('ids',base+'_ids'),('choice',base+'_choice')]:
                eq(z[name+'_'+label],ref[key])
            for a,key in [('visited',first+'_leaves'),('features',base+'_features')]:
                assert bytes(z[name+'_'+a]).hex()==fingerprint(ref[key])
            score = z[name+'_scores']
            np.testing.assert_allclose(score,ref[base+'_values'],rtol=0,atol=2.e-11)
            ix = np.argsort(-score,axis=1,kind='stable')[:,:2]
            eq(np.take_along_axis(ref[base+'_ids'],ix,1),ref[base+'_choice'])
            if base=='Half':
                eq(z[name+'_post'],ref['Half_visits'])
        for round_ in log['rounds']:
            timing = round_['methods'][name][b]
            ref_row = indices if name=='Recent' else ref[base+'_choice'][indices]
            assert timing['choices']==fingerprint(ref_row)
            np.testing.assert_allclose(timing['cost'],price[indices],rtol=0,atol=2.e-11)
            assert timing['error']==float(abs(price[indices]-timing['cost']).max())


def outcome(log,r):
    assert len(log['rounds'])==12 and log['uuid']
    summed = {k:[] for k in ARMS}
    for i,g in enumerate(log['rounds']):
        assert tuple(g['order'])==ARMS[i%6:]+ARMS[:i%6]
        for k in ARMS:
            values = np.array([trial['seconds'] for trial in g['methods'][k]])
            assert values.shape==(2,7) and (values>=0).all()
            np.testing.assert_allclose(values[:,:-1].sum(1),values[:,-1],atol=1.e-10,rtol=0)
            summed[k].append(values[0]+values[1])
    for k in ARMS:
        x = np.array(summed[k])
        for label,series in zip('key tree post merge rank read total'.split(),x.T,strict=True):
            eq(r['times'][k]['periods'][label],[series.min(),np.median(series),series.max()])
        for other in ARMS:
            ratio = np.median(x[:,-1]/np.array(summed[other])[:,-1])
            assert ratio==r['times'][k]['ratios'][other]
    c = r['times']['Half']['ratios']
    assert (r['decision']=='success')==(max(c['Mix'],c['Sample'])<=1.1 and c['Wide']<=.95)
    assert (r['speed']=='success')==(c['Original']<=.98)


def main(out,root):
    cfg,r = load(out/'setup.json'),load(out/'verified.json')
    assert r==load(out/'scores.json') and digest(out/'setup.json')==r['setup']
    assert digest(out/'timings.json')==r['timing']
    assert cfg['spec_sha256']==digest(SPEC) and load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    for ext,label in (('.py','code'),('.cpp','native')):
        assert all(digest(HERE/(k+ext))==h for k,h in cfg[label].items())
    prior = root/'exp_00571/001_pairclue'
    paths,score,hist = audit571.validated(root,prior)
    paths.update({571:prior,578:root/'exp_00578/001_pairstop'})
    table = load(paths[578]/'verified.json')
    assert cfg['archives']['578']==digest(paths[578]/'verified.json')
    assert digest(paths[578]/'lookup.npz')==table['raw']
    assert table['decision']==score['decision']=='success'
    original = np.load(paths[578]/'lookup.npz')
    log = load(out/'timings.json')
    rng = np.random.default_rng(5831)
    for b in (0,1):
        idx = np.r_[rng.choice(3072,32,replace=False),3072+rng.choice(3072,32,replace=False)]
        assert log['build'][b]['profile']==hist['work']['index'][b]
        assert log['build'][b]['pair']==table['space'][b]
        assert digest(out/f'live{b}.npz')==r['raw'][str(b)]
        z = dict(np.load(out/f'live{b}.npz'))
        eq(z['Half_bill'],original['Both'][b])
        eq(z['Original_bill'],original['Original'][b])
        verify(log,cfg,r,z,reference(paths,b),b,idx)
    outcome(log,r)
    print('Verified full live selection, all forecasts, stages and paired decisions')


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
