"""F391. Compare two causal views on previously evaluated subword probabilities."""
from pathlib import Path
import json
import sys
import numpy as np
from audit257 import digest,load
import hedge_probe as task

HERE=Path(__file__).resolve().parent
SPEC=HERE.parent/'tasks/00379-subword-hedge.json'
CODE=('audit257','subword_hedge','hedge_probe','audit391','test_subword_hedge')


def save(path,doc):
    with path.open('x') as f:json.dump(doc,f,allow_nan=False,sort_keys=True)


def inputs(root):
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    cfg=dict(code={k:digest(HERE/(k+'.py')) for k in CODE},numpy=np.__version__,spec_sha256=digest(SPEC))
    rows,archives={},{}
    for i,j in [(376,'width'),(383,'finalists'),(386,'confirm')]:
        p=root/f'exp_{i:05d}'/('001_'+j)
        v=load(p/'verified.json')
        assert v==load(p/'scores.json') and v['setup']==digest(p/'setup.json')
        cfg['f'+str(i)]=digest(p/'verified.json')
        required={376:['bank','references'],383:['direct','forced','choices'],
                  386:['bank','choice-Two','read-Two','references']}[i]
        fields={}
        for k in required:
            name=p/(k+'.npz')
            assert digest(name)==v['raw'][k]
            with np.load(name) as z:fields[k]=dict(z)
        archives[i]=fields
        if i==376:continue
        previous=archives[376] if i==383 else fields
        source=previous['bank']
        query,banks=source['query'],source['bank']
        for q in query:np.testing.assert_array_equal(np.sort(q),np.arange(3840))
        order=query.ravel()
        exposed=np.concatenate([np.isin(q,b) for q,b in zip(query,banks,strict=True)])
        yes,no=[np.flatnonzero(s) for s in (exposed,~exposed)]
        ix=[z[np.argsort(order[z])] for z in (yes,no)]
        for z in ix:np.testing.assert_array_equal(order[z],np.arange(3840))
        short=previous['references']['suffix'][order]
        if i==383:
            use=fields['choices']['accept-Two'][0]
            long=fields['forced']['Two']
            hard=fields['direct']['Two']
        else:
            use=fields['choice-Two']['accepted']
            long=fields['read-Two']['forced']
            hard=fields['read-Two']['direct']
        assert short.shape==long.shape==(7680,32) and use.dtype==np.bool_
        assert np.isfinite([short,long]).all() and min(short.min(),long.min())>=0
        actual,_=task.mix(short,long,use,'Hard')
        np.testing.assert_array_equal(hard,actual)
        assert (hard[no]-short[no]).mean()>0
        r=v['methods']['Two']
        for col,z in [('present',yes),('missing',no)]:
            assert abs(r[col]['cost']-actual[z].mean())<1e-12 and r[col]['opened']==use[z].sum()
        assert r['cost' if i==383 else 'positions']['logical']==task.positions(use,'Hard')
        rows[str(i)]=dict(suffix=short,past=long,accepted=use,present=ix[0],missing=ix[1])
    return cfg,rows


def main(mode,out,root):
    out.mkdir(exist_ok=True,parents=True)
    cfg,inputs_by_panel=inputs(root)
    path=out/'setup.json'
    if mode=='preflight':
        task.controls()
        count=dict(archives=3,queries=7680,hard=2,probability=7,causal=7,bounds=3,decisions=6)
        cfg['observations']=[dict(group=k,metric='errors',value=0,count=n) for k,n in count.items()]
        return save(path,cfg)
    f=load(path)
    assert f.pop('observations') and f==cfg
    panels,raw={},{}
    for name,trial in inputs_by_panel.items():
        panels[name],historical=task.measure(trial)
        dest=out/(name+'.npz')
        if mode=='verify':
            with np.load(dest) as z:
                assert z.files==list(historical)
                for k,a in historical.items():np.testing.assert_array_equal(z[k],a,strict=True)
        else:
            with dest.open('xb') as f:np.savez(f,**historical)
        raw[name]=digest(dest)
        print(name,panels[name]['status'],flush=True)
    status=next(s for s in ['negative','inconclusive','success'] if any(r['status']==s for r in panels.values()))
    r=dict(setup=digest(path),decision=status,panels=panels,raw=raw)
    if mode=='verify':assert r==load(out/'scores.json')
    save(out/('verified.json' if mode=='verify' else 'scores.json'),r)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
