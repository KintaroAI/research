"""F532. Test associative lookup on the balanced F528 open panel."""
from pathlib import Path
import sys
import time
import numpy as np
import recsa_links as routing
from recsa_mentions import panel
from subword_common import HERE,digest,load,write,observations
from test_recsa_follow import tests

SPEC=HERE.parent/'tasks/00520-recsa-follow.json'
MODULES=('recsa_follow','recsa_links','test_recsa_follow','audit532')
F528='f8ffc96f3da4e0ebeb557c7a811cd4e7f397f010b41d1399a3c728415ebf1e00'
eq=np.testing.assert_array_equal


def read(data):
    old=data/'exp_00528/001_openings'
    names=data/'exp_00441/001_locate'
    assert digest(old/'verified.json')==digest(old/'scores.json')==F528
    assert digest(old/'setup.json')==load(old/'verified.json')['setup']
    cfg=load(old/'setup.json')
    assert digest(old/'source.json')==cfg['source']
    assert digest(old/'panel.npz')==load(old/'source.json')['panel']
    assert digest(old/'outputs.npz')==load(old/'verified.json')['raw']
    assert digest(names/'verified.json')==cfg['f441']
    assert digest(names/'setup.json')==load(names/'verified.json')['setup']
    assert digest(names/'pairs.npz')==load(names/'setup.json')['pairs']
    for k,h in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==h
    modules=[*MODULES,'recsa_diversity_search','recsa_partition','recsa_mentions','subword_common']
    code={m:digest(HERE/(m+'.py')) for m in modules}
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    info=dict(f528=F528,f441=cfg['f441'],code=code,spec_sha256=digest(SPEC),numpy=np.__version__)
    with np.load(old/'panel.npz') as f:
        x,q,cue=[f[k][32:] for k in ('ids','q','cue')]
    with np.load(names/'pairs.npz') as f:
        lex=dict(f)
    with np.load(old/'outputs.npz') as f:
        raw={k:f[k] for k in ('key','query','positions','borders','value','Hard_keys','Hard_queries',
                               'Hard_remote','Hard_work','HardFullKey','HardGroupRaw')}
    for fields,fresh in zip(['positions','key','query','borders'],panel(x.astype('i8'),q,lex,True),strict=True):
        eq(raw[fields],fresh)
    assert len(cue)==384 and np.all(np.diff(raw['borders'])>280)
    return info,raw,lex['weights'],cue


def walk(fields,weight,pilot):
    rows=[]
    start=time.perf_counter()
    for i,(a,b) in enumerate(zip(fields['borders'][:-1],fields['borders'][1:])):
        keys,q=fields['Hard_keys'][a:b],fields['Hard_queries'][i]
        prior=fields['value'][a:b]
        if pilot:
            check=routing.path(keys,q,i,'G')
            eq(check['beam']+a,fields['HardGroupRaw'][i])
            eq(check['cost'],fields['Hard_work'][i])
            paid=check['nodes'][:,2]
            assert np.unique(paid[paid>=0]).size>=8
            dot=routing.scores(q,keys)
            assert np.abs(dot-fields['Hard_remote'][a:b]).max()<=1.e-5
            best=routing.finalists(np.arange(b-a),dot,prior)[1,0]
            assert a+best==fields['HardFullKey'][i,0]
        else:
            item=routing.run(keys,q,prior,fields['key'][a:b],fields['query'][i],weight,i)
            eq(item['G_beam']+a,fields['HardGroupRaw'][i])
            rows.append(item)
        if i%128==127:
            print(i+1,'searches',round(time.perf_counter()-start,2),'seconds',flush=True)
    if not pilot:
        return {k:np.stack([row[k] for row in rows]) for k in rows[0]}


def main(mode,out,data):
    out.mkdir(parents=True,exist_ok=True)
    info,p,w,cue=read(data)
    setup=out/'setup.json'
    if mode=='preflight':
        tests()
        walk(p,w,True)
        info['observations']=observations(SPEC,dict(archives=(0,2),banks=(0,384),beam=(0,384),
                                                    planted=(0,6),decisions=(0,4)))
        write(setup,info)
        print('Reproduced F528 views, full corrected choices and beam shortlist prices.')
        return
    old=load(setup)
    assert all(old[k]==v for k,v in info.items()) and not any(x['value'] for x in old['observations'])
    r=walk(p,w,False)
    report=routing.report(cue,p['positions'],p['borders'],r)
    raw=out/'outputs.npz'
    if mode=='run':
        with raw.open('xb') as f:
            np.savez(f,**r)
    elif mode=='verify':
        with np.load(raw) as f:
            assert set(f)==set(r)
            for k in r:
                eq(r[k],f[k],strict=True)
    report.update(setup=digest(setup),raw=digest(raw))
    for arm,stats in report['arms'].items():
        print(arm,stats['first'],stats['eight'],stats.get('decision'),flush=True)
    write(out/('verified.json' if mode=='verify' else 'scores.json'),report)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
