"""F498. Independent CPU softmax, label, bootstrap, ranking and accounting checks."""
from pathlib import Path
from itertools import combinations
import sys

import numpy as np

from audit257 import digest,load

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00486-subword-fidelity.json'
METHODS = ('Local','Recent','Mean','Tree','Time8')
FULL = ('Full',*METHODS)
AT = [0,255,2047,3072,4095]
eq = np.testing.assert_array_equal


def near(a,b):
    np.testing.assert_allclose(a,b,atol=2e-11,rtol=0)


def validate(out,f257,f435,f496):
    cfg,proof = load(out/'setup.json'),load(out/'verified.json')
    assert proof == load(out/'scores.json') and digest(out/'setup.json') == proof['setup']
    assert digest(out/'fixed.json') == proof['fixed']
    assert digest(SPEC) == cfg['spec_sha256'] and load(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    assert all(c['value'] == 0 for c in cfg['observations'])
    assert cfg['sample'] == AT and cfg['seed'] == 4981 and len(cfg['controls']) == 6
    for r in cfg['controls'].values():
        assert r['min_kl'] >= -1.e-10 and r['repriced'] < 1.e-4 and r['cpu_kl_gap'] < 1.e-11
    for module,h in cfg['code'].items():
        assert digest(HERE/(module+'.py')) == h
    for number,path in [(257,f257),(435,f435),(496,f496)]:
        assert digest(path/'verified.json') == digest(path/'scores.json') == cfg[f'f{number}']
    assert digest(f435/'DenseLong-16384.pt') == cfg['checkpoint']
    old = load(f496/'verified.json')
    assert old['raw'] == digest(f496/'outputs.npz') and old['setup'] == digest(f496/'setup.json')
    with np.load(f496/'outputs.npz') as x:
        stats = x['validation_stats']
        assert stats.shape[:4] == (6,4,4,64)
        errors = np.sqrt(stats[...,0].sum((1,2,3))/stats[...,1].sum((1,2,3)))
        head = [FULL[i] for i in np.argsort(errors[1:],kind='stable')+1]
        assert head == cfg['head'] == old['ranking']
    return proof,head,load(out/'fixed.json')


def probabilities(x):
    z = np.exp(x.astype('f8')-x.max(-1,keepdims=True))
    p = z/z.sum(-1,keepdims=True)
    assert (p > 0).all()
    near(p.sum(-1),1.)
    return p


def check_arrays(a,n):
    target = a['target']
    count = n*4096
    assert a['logits'].shape == (6,n,len(AT),10000) and a['logits'].dtype == np.float32
    assert a['choice'].shape == a['bits'].shape == a['kl'].shape == a['legacy'].shape == (6,n,4096)
    assert target.size == count and np.min(a['choice']) >= 0 and np.max(a['choice']) < 10000
    for key in ('kl','bits','legacy','logits'):
        assert np.isfinite(a[key]).all()
    assert (a['bits'] >= 0).all() and not a['kl'][0].any() and a['kl'].min() >= -1.e-10
    assert abs(a['bits']-a['legacy']).max() < 1.e-4
    truth = target[:,AT].ravel()
    reference = probabilities(a['logits'][0].reshape(-1,10000))
    entropy = -(reference*np.log2(reference)).sum(-1)
    for i in range(6):
        q = probabilities(a['logits'][i].reshape(-1,10000))
        loss = -np.log2(q)
        near((reference*loss).sum(-1)-entropy,a['kl'][i][:,AT].ravel())
        near(loss[np.arange(len(truth)),truth],a['bits'][i][:,AT].ravel())
        eq(np.argmax(q,axis=1),a['choice'][i][:,AT].ravel())


def archive(out,src,key,proof):
    n,start = (16,2) if key == 'validation' else (64,17)
    path = out/(key+'.npz')
    assert digest(path) == proof['raw'][key]
    a = dict(np.load(path))
    eq(a['indices'],np.arange(start,start+n))
    f = src/(key+'.bin')
    assert digest(f) == load(src/'verified.json')['splits'][key]['sha']
    corpus = np.memmap(f,dtype='<u2',mode='r')
    idx = 4096*np.arange(start,start+n)[:,None]+np.arange(4096)
    eq(a['text'],corpus[idx])
    eq(a['target'],corpus[idx+1])
    assert idx[0,0] == ((1 if key == 'validation' else 16)+1)*4096
    check_arrays(a,n)
    positions = a['bits'].size
    assert proof['work'][key] == dict(windows=n,forecasts=n*6,positions=positions,
            targets=n*4096,head_queries=positions*4*4,vocabulary_logits=positions*10000,
            divergences=a['kl'][1:].size)
    print('Confirmed',key,'targets and full logits at five positions per row',flush=True)
    return a


def uncertainty(v,draw):
    return [v.mean(),*np.quantile(v[draw].mean(axis=1),[.025,.975])]


def targets(raw,width,rows,draw=None):
    bits = raw['bits'][:,:,-width:]
    top = raw['choice'][:,:,-width:]
    correct = top == raw['target'][None,:,-width:]
    change = top != top[0]
    score = dict(kl=raw['kl'][:,:,-width:].sum(-1)/width, loss=bits.sum(-1)/width,
                 changed=np.count_nonzero(change,axis=-1)/width,
                 error=np.count_nonzero(~correct,axis=-1)/width)
    for j,k in enumerate(FULL):
        row = rows[k]
        assert row['total'] == correct[j].size
        assert row['switches'] == change[j].sum()
        assert row['improved'] == (correct[j] & change[j]).sum()
        assert row['lost'] == (correct[0] & change[j]).sum()
        assert row['improved']-row['lost'] == correct[j].sum()-correct[0].sum()
        for name,a in score.items():
            near(row[name],a[j].mean())
        if draw is not None:
            near(row['distance'],uncertainty(score['kl'][j],draw))
            d = uncertainty(score['loss'][j]-score['loss'][0],draw)
            e = uncertainty(score['error'][j]-score['error'][0],draw)
            near(row['delta'],d)
            near(row['rate'],e)
            verdict = ('negative' if d[0] >= .02 or e[0] >= .005 else
                       'inconclusive' if d[2] >= .02 or e[2] >= .005 else 'success')
            assert row['quality'] == verdict
    return {field:dict(zip(METHODS,a[1:],strict=True)) for field,a in score.items() if field != 'error'}


def rankings(fixed,values,test,draw):
    assert test['prediction'] == fixed
    counts = {}
    for metric,v in values.items():
        check = test['comparisons'][metric]
        order = sorted(METHODS,key=lambda k:v[k].mean())
        assert order == check['order']
        best = fixed[0] == order[0] and v[order[0]].mean() < v[order[1]].mean()
        assert check['best'] == best
        misplaced = [[x,y] for x,y in combinations(fixed,2) if v[x].mean() >= v[y].mean()]
        assert misplaced == check['misses']
        predicted = {k:a[draw].mean(1) for k,a in v.items()}
        count = sum((predicted[x]<predicted[y]).astype(int) for x,y in combinations(fixed,2))
        hits = 10-len(misplaced)
        counts[metric] = hits,count
        low,high = np.quantile(count,[.025,.975])
        near([hits,low,high],check['pairs'])
        decision = ('negative' if hits < 8 or not best else 'success' if low > 5 else 'inconclusive')
        assert check['decision'] == decision
    diff = counts['kl'][0]-counts['loss'][0]
    low,high = np.quantile(counts['kl'][1]-counts['loss'][1],[.025,.975])
    near([diff,low,high],test['extra'])
    x,y = [test['comparisons'][k]['decision'] for k in ('kl','loss')]
    if x == 'success' and y == 'negative' and low > 0:
        status = 'success'
    elif diff <= 0 or y == 'success' or x == 'negative':
        status = 'negative'
    else:
        status = 'inconclusive'
    assert status == test['stronger']


def check_results(val,report,proof,head,locked):
    draw = np.random.default_rng(4981).choice(64,(5000,64))
    for name,width in [('complete',4096),('tail',1024)]:
        fixed = locked[name]
        expected = targets(val,width,fixed['table'])
        orders = dict(head=head)
        for metric in ('loss','kl'):
            orders[metric] = sorted(METHODS,key=lambda k:expected[metric][k].mean())
        assert fixed['orders'] == orders
        compare = proof['report'][name]
        values = targets(report,width,compare['table'],draw)
        for k,v in orders.items():
            rankings(v,values,compare['tests'][k],draw)
        costs = compare['costs']
        assert len(costs) == 10
        for a,b in combinations(METHODS,2):
            diff = values['loss'][a]-values['loss'][b]
            near(costs[a+'-'+b],uncertainty(diff,draw))
    result = proof['report']['complete']['tests']['head']
    status = {k:v['decision'] for k,v in result['comparisons'].items()}
    assert proof['decision'] == dict(status,stronger=result['stronger'])


def main(out,f257,f435,f496):
    proof,head,locked = validate(out,f257,f435,f496)
    inputs = [archive(out,f257,name,proof) for name in ('validation','report')]
    check_results(*inputs,proof,head,locked)
    print('Independent full-vocabulary KL, rankings, loss and work accounting passed.')


if __name__ == '__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
