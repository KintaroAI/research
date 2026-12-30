"""F323. Verify fixed F301 choices, opened messages and F258 predictions entirely on CPU."""
from pathlib import Path
import sys

import numpy as np

from audit257 import digest,load
import audit301 as ref
from audit301 import N,M,TOTAL,check,equal

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00311-subword-deploy.json'
READERS = ('Mean','Eight','Dual')
ROUTES = ('All','Both','Recent','Located')
BASELINES = {'Full':'All','Recent2Exact':'Recent','Both2Read':'Both'}


def read(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def bindings(out,paths):
    setup,record = load(out/'setup.json'),load(out/'verified.json')
    assert record==load(out/'scores.json') and digest(out/'setup.json')==record['setup']
    assert setup['replayed'] is True and '4090' in setup['device']
    spec = load(SPEC)
    assert setup['spec_sha256']==digest(SPEC) and spec['plan_sha256']==digest(SPEC.with_suffix('.md'))
    for gate,item in zip(spec['input']+spec['control']+spec['measurement'],setup['observations'],strict=True):
        assert (gate['group'],gate['metric'])==(item['group'],item['metric'])
        assert gate['op']=='==' and item['value']==gate['limit'] and item['count']>=gate['min_count']
    assert {'audit323','subword_deploy'}<=setup['code'].keys()
    for key,h in setup['code'].items():
        assert digest(HERE/(key+'.py'))==h
    arms = {263:'Mean',314:'Eight',320:'Dual'}
    for n,path in zip((257,258,263,284,289,293,301,314,320),paths,strict=True):
        meta,data = load(path/'setup.json'),load(path/'verified.json')
        assert setup[f'f{n}']==digest(path/'verified.json') and data==load(path/'scores.json')
        assert digest(path/'setup.json')==(data['training'] if n==258 else data)['setup']
        for key in setup.keys()&meta.keys():
            if key.startswith('f') and key[1:].isdigit():
                assert meta[key]==setup[key]
        if n==257:
            assert digest(path/'report.bin')==data['splits']['report']['sha']
            assert digest(path/'pieces.json')==meta['artifacts']['pieces.json']
        elif n==258:
            assert digest(path/'rows.json')==data['rows']
            assert digest(path/'terminal.pt')==data['training']['weights']
        elif n in arms:
            name = arms[n]
            for suffix,k in [('.npz','raw'),('.pt','weights')]:
                assert digest(path/(name+suffix))==data['updates'][name][k]
        elif n in (293,301):
            assert setup['frozen']==meta['frozen'] and setup['device']==meta['device']
            if n==293:
                assert data['qualified']
                keys = ['examples','Mean','results-MeanOpen','results-Full']
            else:
                prior = data
                keys = ['live','orders','similarities',*('results-'+k for k in BASELINES)]
            for key in keys:
                assert digest(path/(key+'.npz'))==data['raw'][key]
    keys = {r+s for r in READERS for s in ROUTES}
    assert set(record['stats'])==keys and set(record['opening'])==set(READERS)
    assert set(record['raw'])==set(READERS)|{'results-'+k for k in keys}
    for key,h in record['raw'].items():
        assert digest(out/(key+'.npz'))==h
    return record,prior


def masks(f301,cues):
    """Keep the original selection independent of the new payload, including tie priorities."""
    with np.load(f301/'orders.npz',allow_pickle=False) as orders:
        both,recent,priority = orders['Both'],orders['Recent'],orders['priority']
    with np.load(f301/'similarities.npz',allow_pickle=False) as archive:
        scores = archive['Both']
    assert np.isfinite(scores).all() and scores.shape==(TOTAL,8)
    equal(recent,np.tile(np.arange(7,-1,-1),(1,TOTAL,1)))
    rng = np.random.default_rng(3012)
    draw = np.array([rng.permutation(8) for _ in range(N+M)])
    equal(priority,np.vstack([draw[:N],np.repeat(draw[N:],2,axis=0)]))
    equal(both,np.lexsort((priority,-scores),axis=1)[None])
    cue = np.repeat(cues//64,2)
    located = np.zeros((1,2*M,8),bool)
    located[0,np.arange(2*M),cue] = True
    located[0,np.arange(2*M),np.where(cue==7,6,7)] = True
    return dict(All=np.ones_like(recent,dtype=bool),Recent=recent.argsort(-1)<2,
                Both=both.argsort(-1)<2,Located=located)


def opening(path,name,out,src,cues,f293):
    raw = read(out/(name+'.npz'))
    ids,wire = raw['ids'],raw['wire']
    assert ids.shape==src.shape and ids.dtype==np.uint16 and ids.max()<10000
    assert wire.dtype==np.uint8 and wire.shape==(TOTAL*8,1024)
    for piece in np.split(wire,12):
        values = np.ascontiguousarray(piece).view('<f2').reshape(-1,256).astype(float)
        np.testing.assert_allclose(np.square(values).sum(1),1,rtol=0,atol=.002)
    z = wire[8*N:].reshape(M,2,8,1024)
    changed = (z[:,0]!=z[:,1]).any(2)
    assert not (changed & (np.arange(8)!=cues[:,None]//64)).any()
    if name=='Mean':
        with np.load(f293/'Mean.npz',allow_pickle=False) as f:
            equal(wire[:8*N],f['text'])
            equal(wire[8*N:],f['names'])
            equal(ids[:N].reshape(N,512),f['read'])
            equal(ids[N:].reshape(2*M,512),f['restored'])
    # Compare the report windows common to F293's stride 960 and F263's stride 768.
    x = 960*np.arange(N)[:,None]+64*np.arange(8)
    common = (x%768==0)&(x//768<N)
    idx = x[common]//768
    assert len(idx)>1000
    with np.load(path/(name+'.npz'),allow_pickle=False) as saved:
        equal(src[:N][common],saved['ids'][idx])
        equal(wire[:8*N].reshape(N,8,1024)[common],saved['wire3'][idx])
        equal(ids[:N][common],saved['pred'][3,0,idx])
    return ids


def outcomes(folder,key,record,use,body,tail,targets,cues,restored,full,f293):
    y = read(folder/('results-'+key+'.npz'))
    k = int(use[0,0].sum())
    assert use.shape[0]==1 and (use.sum(2)==k).all()
    ref.hashes(y,use,body,tail)
    if key in ('MeanAll','Full'):
        with np.load(f293/('results-'+('MeanOpen' if key=='MeanAll' else 'Full')+'.npz')) as f:
            for field in ('cost','pred','names'):
                equal(y[field][0],f[field])
    stats,values = ref.recount(y,use,k,targets,cues,restored,full)
    check(record['stats'][key],stats)
    # Check the actual candidates and target costs before resampling complete examples.
    a,b,c,d = y['names'].reshape(M,4).T
    equal(values['names'],(a>b)&(d>c))
    for label in ('names','cross'):
        assert np.all(np.exp2(y[label]).sum(-1)<=1+1e-12)
    if use.shape[1]==TOTAL:
        assert y['pred'].dtype==np.uint16
        wrong = y['pred'][0]!=targets
        assert (y['cost'][0][wrong]>=1-1e-10).all()
        equal(values['bits'],-y['cost'][0].mean(1))
    else:
        assert not {'cost','pred'}&y.keys()
    return values


def interval(delta):
    n = len(delta)
    rng = np.random.default_rng(2931)
    resamples = [delta[rng.integers(n,size=(125,n))].mean(1) for _ in range(40)]
    return dict(estimate=delta.mean(),ci95=np.percentile(np.concatenate(resamples),[2.5,97.5]))


def comparisons(values):
    contrasts = [(a+s,'Mean'+s) for a in ('Eight','Dual') for s in ROUTES]
    contrasts += [('EightAll','Full'),('EightBoth','Both2Read'),('EightBoth','Recent2Exact')]
    result = {}
    for left,right in contrasts:
        fields = ['names'] if left.endswith('Located') else ['names','bits']
        result[left+'-'+right] = {k:interval(values[left][k]-values[right][k]) for k in fields}
    return result


def verdict(comparisons):
    change = comparisons['EightAll-MeanAll']['names']
    all_open = comparisons['EightAll-Full']
    few = comparisons['EightBoth-Recent2Exact']
    ok = (change['estimate']>=.03 and change['ci95'][0]>0
          and all_open['names']['ci95'][0]>-.05 and all_open['bits']['ci95'][0]>-.01)
    useful = few['names']['ci95'][0]>0 and few['bits']['ci95'][0]>-.01
    return 'success' if ok else 'negative',bool(useful)


def main(out,*paths):
    record,prior = bindings(out,paths)
    f257,f258,f263,_,_,f293,f301,f314,f320 = paths
    src,tail,targets,cues,_ = ref.cases(f257,f258,f293)
    use = masks(f301,cues)
    with np.load(f293/'results-Full.npz') as f:
        a,b,c,d = f['names'].reshape(M,4).T
        full = (a>b)&(c<d)
    assert full.sum()==374
    old = read(f301/'live.npz')['ids']
    summary,original = ref.fidelity(src,old,cues)
    check(prior['opening'],summary)
    values = {}
    for name,scenario in BASELINES.items():
        decoded = name=='Both2Read'
        values[name] = outcomes(f301,name,prior,use[scenario],old if decoded else src,tail,targets,
                                cues,original if decoded else np.ones_like(original),full,f293)
    for name,path in zip(READERS,(f263,f314,f320),strict=True):
        ids = opening(path,name,out,src,cues,f293)
        summary,restored = ref.fidelity(src,ids,cues)
        check(record['opening'][name],summary)
        for scenario,selection in use.items():
            key = name+scenario
            values[key] = outcomes(out,key,record,selection,ids,tail,targets,cues,restored,full,f293)
    paired = comparisons(values)
    check(record['paired'],paired)
    status,useful = verdict(paired)
    assert record['decision']==status and record['useful'] is useful
    print('F323 independent recount passed',status,'useful',useful)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==11
    main(*map(Path,sys.argv[1:]))
