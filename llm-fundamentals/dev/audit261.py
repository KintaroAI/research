"""F261. Independent slot recount, event scoring and clustered paired effects on CPU."""
from hashlib import sha256
import math
from pathlib import Path
import sys

import numpy as np

from audit257 import digest, load
import audit259
import audit260
import subword_events as events

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00249-subword-prior.json'


def balances(vectors, center):
    """Compare physical candidate 0 vs 1. Use half credit for ties or zero norm."""
    x = (vectors.astype('f8')-center).reshape(len(vectors),4,2,-1)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    x = np.divide(x,n,out=np.zeros_like(x),where=n>0)
    groups = len(x)
    result = np.zeros((groups,3))
    for i in range(4):
        for j in ((2,3) if i < 2 else (0,1)):
            for d in range(2):
                valid = (n[:,i,d,0] > 0) & (n[:,j,:,0] > 0).all(axis=1)
                delta = np.einsum('ij,ij->i',x[:,i,d],x[:,j,0]-x[:,j,1])
                hit = np.where(valid & (abs(delta)>1e-9), (delta>0) == (d==0), .5)
                result[:,1+(i%2 != j%2)] += hit/8
    result[:,0] = result[:,1:].mean(axis=1)
    return result


def effects(groups, delta):
    """Bootstrap whole pairs, preserving counts of surviving objects for each pair."""
    keys = sorted(set(g[:2] for g in groups))
    index = np.array([keys.index(g[:2]) for g in groups])
    n = len(keys)
    weights = np.random.default_rng(260).multinomial(n,[1/n]*n,5000)
    summed = np.stack([np.bincount(index,weights=y) for y in delta.T],axis=1)
    draws = (weights @ summed)/(weights @ np.bincount(index))[:,None]
    omitted = np.array([delta[[a != who and b != who for a,b,_ in groups]].mean(axis=0)
                        for who in sorted(set(name for pair in keys for name in pair))])
    return {label:dict(estimate=float(delta[:,j].mean()),
                       ci95=np.percentile(draws[:,j],[2.5,97.5]).tolist(),
                       leave_actor_range=[omitted[:,j].min(),omitted[:,j].max()])
            for j,label in enumerate(('all','same_order','opposite_order'))}


def controls(folder, setup, f257, f258, f259, f260):
    assert setup['spec_sha256'] == digest(SPEC) and '3090' in setup['device']
    assert set(setup['signatures']) == set(audit259.ARMS)
    assert len(set(setup['signatures'].values())) == 3
    for name, sha in setup['code'].items():
        assert sha == digest(HERE/(name+'.py'))
    plan = load(SPEC)
    assert plan['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    gates = plan['input']+plan['control']+plan['measurement']
    for gate, obs in zip(gates, setup['observations'], strict=True):
        assert obs['group'] == gate['group'] and obs['metric'] == gate['metric']
        assert gate['op'] == '==' and gate['limit'] == obs['value']
        assert obs['count'] >= gate['min_count']
    for name, path in zip(('f257','f258','f259','f260'),(f257,f258,f259,f260),strict=True):
        assert setup[name] == digest(path/'verified.json')
        record = load(path/'verified.json')
        assert record == load(path/'scores.json')
        info = record['training'] if name == 'f258' else record
        assert info['setup'] == digest(path/'setup.json')
        if path != f257:
            assert load(path/'setup.json')['f257'] == setup['f257']
    dense = load(f258/'verified.json')
    assert setup['weights'] == dense['training']['weights'] == digest(f258/'terminal.pt')
    donor = load(f258/'setup.json')
    for name in ('subword_common','subword_dense','subword_model'):
        assert donor['code'][name] == digest(HERE/(name+'.py'))
    assert donor['spec_sha256'] == digest(HERE.parent/'tasks/00246-subword-dense.json')
    assert setup['prior_seconds'] == dense['training']['seconds']
    assert setup['prior_decision'] == dense['decision']
    assert dense['text']['bits'] < dense['text']['unigram']
    assert setup['initial'] != setup['scratch'] == load(f259/'setup.json')['initial']
    assert load(f260/'setup.json')['f259'] == setup['f259']
    for path in (f259,f260):
        for name, value in load(path/'setup.json')['code'].items():
            assert value == digest(HERE/(name+'.py'))
    for key, value in setup['rms']['prior'].items():
        assert value > 0 and math.isfinite(value)
        assert (value == setup['rms']['scratch'][key]) == (key != 'words')
    agreement = load(folder/'agreement.json')
    assert set(agreement) == set(audit259.ARMS)
    assert all(0 <= err <= 1e-5 for err in agreement.values())


def slots(folder,name,record,ids,length):
    audit259._schedule(folder,name,record,length)
    with np.load(folder/(name+'.npz')) as data:
        np.testing.assert_array_equal(ids,data['ids'])
        wire, vectors = data['wire'], data['vectors']
        pred, loss, codes = data['pred'], data['loss'], data['codes']
    if name != 'Hard':
        assert codes.size == 0
        codes = None
    audit259._serialization(wire,vectors,codes)
    item = audit259.measure(ids,pred,loss,wire,vectors,codes)
    audit259._recount(ids,pred,wire,item)
    audit259._messages(wire,pred,item)
    assert (loss[pred != ids] >= .99995).all()
    for i, key in enumerate(audit259.CONDITIONS):
        assert abs(math.fsum(loss[i].flat)/ids.size-item[key]['bits']) < 1e-10
    return item


def audit(folder,f257,f258,f259,f260,cache):
    result = load(folder/'verified.json')
    assert result == load(folder/'scores.json') and result['setup'] == digest(folder/'setup.json')
    setup = load(folder/'setup.json')
    controls(folder,setup,f257,f258,f259,f260)
    source = load(f257/'verified.json')
    assert source['decision'] == 'success'
    for k, info in source['splits'].items():
        assert info['sha'] == digest(f257/(k+'.bin'))
    panels = events.build(f257,cache)
    assert setup['panels'] == {k:p.audit for k,p in panels.items()} == load(f260/'setup.json')['panels']
    assert setup['controls'] == {k:events.qualify(p) for k,p in panels.items()}
    panel = panels['report']
    assert len(panel.groups) == 527 and panel.audit['pairs'] == 66
    text = np.fromfile(f257/'report.bin',dtype='<u2')
    ids = text[np.arange(16384)[:,None]*120+np.arange(8)]
    length = source['splits']['train']['tokens']
    starts = np.random.default_rng(2591).integers(0,length-7,size=10000*256)
    assert sha256(starts).hexdigest() == setup['starts']
    steps = np.arange(1,10001)
    decay = .00005+.000225*(1+np.cos((steps-400)*np.pi/9600))
    rates = np.where(steps<=400,.0005*steps/400,decay).astype('f4')
    assert sha256(rates).hexdigest() == setup['rates']
    scratch = load(f259/'verified.json')
    baseline = load(f260/'verified.json')
    for key in ('arms','updates','raw','events','paired','passed'):
        assert set(result[key]) == set(audit259.ARMS)
    passed = {}
    for name in audit259.ARMS:
        old = scratch['updates'][name]
        assert old['weights'] == load(f260/'setup.json')['weights'][name]
        assert slots(f259,name,old,ids,length) == scratch['arms'][name]
        item = slots(folder,name,result['updates'][name],ids,length)
        assert item == result['arms'][name]
        prev_path, path = f260/(name+'.npz'), folder/(name+'-events.npz')
        assert digest(prev_path) == baseline['raw'][name] and digest(path) == result['raw'][name]
        audit260._arm(panel,prev_path,name,baseline['arms'][name])
        good = audit260._arm(panel,path,name,result['events'][name])
        with np.load(prev_path) as prev, np.load(path) as new:
            delta = balances(new['vectors'],new['center'])-balances(prev['vectors'],prev['center'])
        paired = effects(panel.groups,delta)
        paired['exact'] = item['clean']['exact']-scratch['arms'][name]['clean']['exact']
        assert paired == result['paired'][name]
        op = paired['opposite_order']
        passed[name] = bool(good and paired['exact'] >= -.01 and op['estimate'] >= .05 and op['ci95'][0] > 0)
    assert passed == result['passed']
    assert result['decision'] == ('success' if passed['Vector'] else 'negative')
    print('F261 CPU audit',result['decision'],passed)


if __name__ == '__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))
