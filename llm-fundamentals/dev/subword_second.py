"""F308. Decide whether to spend a second expansion on a frozen F307 query."""
from pathlib import Path
import json
import sys

import numpy as np

from audit257 import digest, load
import descent_probe as tree

SPEC = Path(__file__).resolve().parents[1]/'tasks/00296-subword-second.json'
CAL = np.arange(0,42,3)
TEST = np.setdiff1d(np.arange(42),CAL)
RULES = ('HalfGap','ChildGap','LowBest','HighRival')
RATES = (25,50,75)
TIE = 1e-9


def signals(half, child):
    """Select a branch before indexing child scores. Ties always pay for both."""
    branch = half.argmax(-1)
    rival = np.min(half,-1)
    inside = np.take_along_axis(child,(2*branch)[...,None]+np.arange(2),axis=-1)
    gap = half.max(-1)-rival
    return np.stack((gap, np.abs(inside[...,0]-inside[...,1]), inside.max(-1), -rival)), gap<=TIE


def masks(x,ties):
    threshold = np.quantile(x[:,CAL].reshape(4,-1),np.asarray(RATES)/100,axis=1).T
    return threshold, (x[:,None,TEST] <= threshold[:,:,None,None,None,None]) | ties[TEST]


def evaluate(w,exact):
    hit = tree.correct(w)
    return np.stack((hit,hit*exact))


def paths(saved, rows):
    keys = tree.keys(saved['query'][0],saved['center16'])
    half = tree.scores(keys,tree.keys(saved['half'][0],saved['center32']))
    child = tree.scores(keys,tree.keys(saved['child'][0],saved['center16']))
    # Establish every gate before evaluating with labels or full access.
    x,tied = signals(half,child)
    thresholds, reopen = masks(x,tied)
    hidden = np.arange(4)//2 != half.argmax(-1)[...,None]
    altered = np.where(hidden,1000.-child,child)
    np.testing.assert_array_equal(signals(half,altered)[0],x)
    full,greedy,_,_ = tree.route(half,child)
    index = np.argsort(tree.ORDER,axis=-1)[None,None,...,None]
    orig = rows.reshape(42,2,4,16)[:,::-1,None]
    exact = (np.take_along_axis(saved['text'][0],index,axis=3)==orig).all(-1)
    return dict(half=half,child=child,exact=exact,thresholds=thresholds,reopen=reopen,
                full=evaluate(full,exact),greedy=evaluate(greedy,exact))


def draws():
    rng = np.random.default_rng(3081)
    return np.column_stack([rng.choice(np.flatnonzero(TEST%2==k),(5000,14)) for k in (0,1)])


def compare(v, subset):
    full = v['full'][:,TEST].reshape(2,28,-1)
    greedy = v['greedy'][:,TEST].reshape(2,28,-1)
    gain = full-greedy
    choose = subset.reshape(28,-1)
    fractions = choose.mean(1)
    rate = choose.mean()
    conditional = greedy+gain*choose
    rows = draws()
    def interval(point,boot):
        return dict(estimate=float(point),ci95=np.quantile(boot,[.025,.975]).tolist())
    def stats(x):
        return interval(x.mean(),x.mean(1)[rows].mean(1))
    budget = fractions[rows].mean(1)
    assert abs(choose.sum() - choose.size*rate)<1e-8
    record = dict(fraction=interval(rate,budget), expansions=float(2+rate), scores=float(4+2*rate))
    for m,key in enumerate(('address','joint')):
        actual = conditional[m]
        advantage = gain[m]
        random = greedy[m].mean()+rate*advantage.mean()
        independence = ((actual-greedy[m]).mean(1)[rows].mean(1)
                        - budget*advantage.mean(1)[rows].mean(1))
        best = np.sort(advantage.ravel())[::-1][:choose.sum()].sum()
        record[key] = dict(rate=stats(actual), over_full=stats(actual-full[m]),
                           over_greedy=stats(actual-greedy[m]),random=float(random),
                           over_random=interval(actual.mean()-random,independence),
                           over_local=stats(advantage*(choose-fractions[:,None])),
                           rescues=float((choose*np.maximum(advantage,0)).mean()),
                           harms=float((choose*np.maximum(-advantage,0)).mean()),
                           hindsight=float(greedy[m].mean()+best/choose.size))
    record['passed'] = bool(rate<=.55 and
        all(record[k]['over_random']['ci95'][0]>0 and record[k]['over_full']['ci95'][0]>-.05
            for k in ('address','joint')))
    return record


def baseline(v):
    return {k:{m:v[k][i,TEST].mean().item() for i,m in enumerate(('address','joint'))}
            for k in ('full','greedy')}


def bind(f307,f290):
    assert digest(SPEC.with_suffix('.md')) == load(SPEC)['plan_sha256']
    files = ['subword_second','test_subword_second','audit308','audit257',
             'descent_probe','keyrate_codec','neighbor_probe']
    cfg = dict(spec_sha256=digest(SPEC),numpy=np.__version__,
               code={k:digest(Path(__file__).with_name(k+'.py')) for k in files})
    for key,root in (('f290',f290),('f307',f307)):
        s = load(root/'verified.json')
        assert s == load(root/'scores.json') and s['setup'] == digest(root/'setup.json')
        cfg[key] = digest(root/'verified.json')
    assert load(f307/'setup.json')['f290'] == cfg['f290']
    assert digest(f290/'panel.npz') == load(f290/'verified.json')['raw']['panel']
    with np.load(f290/'panel.npz') as f:
        rows = f['ids'][0]
    assert len(np.unique(np.r_[CAL,TEST])) == 42 and np.count_nonzero(TEST%2) == 14
    results = {}
    for name in tree.ARMS:
        path = f307/(name+'.npz')
        assert digest(path)==s['raw'][name]
        with np.load(path) as saved:
            results[name] = v = paths(saved,rows)
        for key,policy in (('full','Expanded'),('greedy','Greedy')):
            for i,metric in enumerate(('address','joint')):
                np.testing.assert_allclose(v[key][i].mean((1,2,3)),
                    s['arms'][name][policy][metric]['episodes'],atol=1e-12,rtol=0)
        assert v['reopen'].shape == (4,3,28,2,24,4)
        assert np.isfinite(v['thresholds']).all()
        for subset in v['reopen'].reshape(12,28,-1):
            assert abs(subset.sum()-subset.mean(1).sum()*subset.shape[1])<1e-8
    return cfg, results


def write(path,x):
    with path.open('x') as f:
        json.dump(x,f,sort_keys=True,allow_nan=False)
        f.write('\n')


def main(mode,out,f307,f290):
    assert mode in ('preflight','run','verify')
    cfg, sources = bind(f307,f290)
    if mode=='preflight':
        from test_subword_second import controls
        controls()
        n = dict(prior=2,split=42,known=4,earlier=3,causal=3,budget=3)
        cfg['observations'] = [dict(group=k,metric='errors',value=0,count=v) for k,v in n.items()]
        out.mkdir(exist_ok=True,parents=True)
        return write(out/'setup.json',cfg)
    known = load(out/'setup.json')
    assert known.pop('observations') and known==cfg
    result = dict(setup=digest(out/'setup.json'),arms={},raw={})
    for name,v in sources.items():
        path = out/(name+'.npz')
        if mode=='run':
            with path.open('xb') as f:
                np.savez(f,**v)
        with np.load(path) as f:
            for k,a in v.items():
                np.testing.assert_array_equal(a,f[k])
        result['raw'][name] = digest(path)
        data = result['arms'][name] = baseline(v)
        for i,key in enumerate(RULES):
            for j,rate in enumerate(RATES):
                view = data[key+str(rate)] = compare(v,v['reopen'][i,j])
                print(name,key,rate,view['fraction']['estimate'],view['address']['rate']['estimate'],
                      view['joint']['rate']['estimate'],view['passed'])
    result['decision'] = 'success' if result['arms']['Both']['HalfGap50']['passed'] else 'negative'
    if mode=='verify':
        assert result==load(out/'scores.json')
    write(out/('verified.json' if mode=='verify' else 'scores.json'),result)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
