"""F214. Native 8K training and scope tests on a single widened layer."""
from functools import partial
import gc
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

import branch_bridge as bridge
import branch_long as core
from crossed_graph import digest, write

SPEC=bridge.SPEC.with_name('00202-bridge-long.json')
pilot, names, read=core.pilot, core.names, core.read
ARMS=bridge.ARMS


def pinned(folder,arm,s):
    name=f'{arm}-{s}'
    item=read(folder/(name+'-verified.json'))
    assert item['saved']==digest(folder/(name+'-scores.json'))
    assert item['checkpoint']==digest(folder/(name+'-resume.pt'))
    assert read(folder/(name+'.json'))['resume_sha']==item['checkpoint']
    return read(folder/(name+'-scores.json'))


def inputs(cache,old,timing,prior,recall,small,previous,probe,short):
    assert digest(SPEC.with_suffix('.md'))==read(SPEC)['plan_sha256']
    req=bridge.inputs(cache,old,timing,small,probe)
    setup=read(short/'setup.json')
    assert all(setup[k]==v for k,v in req.items())
    gate=read(short/'verified.json')
    assert gate['setup']==digest(short/'setup.json') and gate['decision']=='success'
    originals=core.inputs(cache,old,timing,prior,recall,small)
    full=read(previous/'setup.json')
    assert all(full[k]==v for k,v in originals.items())
    assert full['cards']['1461']==core.device(1461)
    for a in ('Key','Dense'):
        label=a+'-1461'
        pinned(previous,a,1461)
        assert read(previous/(label+'.json'))['source']==originals['source']
    assert {k:req['source'][k] for k in originals['source']}==originals['source']
    active=[a for a in ARMS if gate['rows'][a]['learned'] and gate['rows'][a]['fast']]
    assert active[:2]==['Narrow','Bridge']
    for a in active:
        core.pilot_path(short,a)
    return dict(req,spec_sha256=digest(SPEC),driver=digest(Path(__file__)),
        core=originals['sources'],active=active,controls={s:digest(previous/(s+'-1461-verified.json'))
        for s in ('Dense','Key')},prior=originals['prior'],recall=originals['recall'],
        comparison=digest(previous/'setup.json'),pilot=digest(short/'verified.json'))


def preflight(out,evidence,cache,short,previous):
    training=core.base.rows(cache,'train')
    valid=core.base.rows(cache,'validation')
    results={}
    full=read(previous/'setup.json')
    for seed in core.SEEDS:
        starts=read(previous/f'device-{seed}.json')
        for arm in evidence['active']:
            if seed==1462 and arm=='Local4':
                continue
            check=core.control(out,seed,arm,short,training,valid,evidence)
            check['errors']=int(check['initial']!=starts['records']['Dense']['initial']
                            or check['draw']!=evidence['draws'][str(seed)])
            results[f'{arm}-{seed}']=check
            print(seed,arm,check,flush=True)
            gc.collect()
    n=len(results)
    d=pinned(previous,'Dense',1461)
    vals=[(sum(r['errors'] for r in results.values()),n),
          (max(r['pilot'] for k,r in results.items() if k.endswith('1461')),len(evidence['active'])),
          (sum(r['restore'] for r in results.values()),n),(min(r['movement'] for r in results.values()),n),
          (max(r['causal'] for r in results.values()),n),(d['intact']['measure']['both'],1)]
    spec=read(SPEC)
    assert full['cards']['1461']==core.device(1461)
    obs=[dict(metric=g['metric'],group=g['group'],value=float(v),count=k)
         for g,(v,k) in zip(spec['input']+spec['control']+spec['measurement'],vals,strict=True)]
    write(out/'setup.json',dict(**evidence,records=results,observations=obs))


@torch.inference_mode()
def scope(out,arm,seed,prior,replay):
    label=f'{arm}-{seed}'
    m=core.op.model(arm,seed).eval()
    file=out/(label+'-resume.pt')
    state=torch.load(file,map_location='cpu',weights_only=True)
    m.load_state_dict(state['model'])
    rows,ids=names.fixtures(prior)
    saved=read(out/(label+'-scope.json')) if replay else None
    r={}
    def score(key,index):
        group=rows[index]
        x=ids[index]
        if replay:
            raw=np.array(saved[key]['scores'])
            ref=names.audit.log_scores(m,group,x.numpy(),False,'cuda')
            np.testing.assert_allclose(raw,ref,atol=1e-6,rtol=0)
        else:
            raw=names.probe.score(m,group,x)
        assert np.isfinite(raw).all()
        return dict(scores=raw.tolist(),measure=names.measure(raw,group))
    r['far']=score('far',names.FAR)
    if arm=='Bridge':
        block=m.layers[m.wide_layer-1]
        assert block.prior==4
        block.prior=1
        r['narrow']=score('narrow',names.MAIN)
    if arm=='Local4':
        pairs=read(out/(label+'-scores.json'))
        assert pairs['intact']==pairs['erased']
    r['checkpoint']=digest(file)
    if replay:
        assert saved==r
        r['saved']=digest(out/(label+'-scope.json'))
    write(out/(label+('-scope-verified.json' if replay else '-scope.json')),r)
    print(label,'far',r['far']['measure']['both'],'narrow',r.get('narrow',{}).get('measure',{}).get('both'))


def judge(result):
    full=result['Dense']
    n=full['intact']['measure']['both']
    assert n>=80
    item=result['Bridge']
    test=item['intact']
    metrics=test['measure']
    gain={k:core.comparison(test,v) for k,v in (
        ('narrow',result['Narrow']['intact']),('ablation',item['scope']['narrow']),
        ('erasure',item['erased']),('key',result['Key']['intact']))}
    speed=full['seconds']/item['seconds']
    checks=dict(recall=metrics['both']>=.8*n,positive=metrics['median']>0,
        fast=speed>=1.25,loss=test['report']['bpb']<=full['intact']['report']['bpb'],
        narrow=gain['narrow']['ci'][0]>0,ablation=gain['ablation']['ci'][0]>0)
    return dict(speed=speed,gains=gain,gates=checks,remote=gain['erasure']['ci'][0]>0,
                decision='success' if all(checks.values()) else 'negative')


def summarize(out,previous):
    sources={}
    results={}
    for s in core.SEEDS:
        if s==1462 and not (out/'Bridge-1462-scope-verified.json').exists():
            continue
        data=results[str(s)]={}
        for a in ('Dense','Key',*ARMS):
            name=f'{a}-{s}'
            reference=a in ('Dense','Key')
            folder=previous if reference else out
            path=folder/(name+'-verified.json')
            if not path.exists():
                continue
            item=pinned(folder,a,s)
            sources[name]=digest(path)
            if not reference:
                sc=read(out/(name+'-scope-verified.json'))
                assert sc['saved']==digest(out/(name+'-scope.json'))
                assert sc['checkpoint']==item['checkpoint']
                sources[name+'-scope']=sc['saved']
                item['scope']=sc
            data[a]=item
    verdict=judge(results['1461'])
    if '1462' in results:
        second=results['1462']
        x=second['Bridge']['intact']
        verdict['second']={a:core.comparison(x,second[a]['intact']) for a in ('Dense','Key','Narrow') if a in second}
    write(out/'verified.json',dict(setup=digest(out/'setup.json'),sources=sources,**verdict))
    print(verdict)


def main(mode,out,cache,old,timing,prior,recall,small,previous,probe,short,seed,arm):
    assert __debug__ and seed in core.SEEDS and arm in ARMS
    out.mkdir(exist_ok=True,parents=True)
    torch.use_deterministic_algorithms(True)
    with pilot.native.native():
        info=inputs(cache,old,timing,prior,recall,small,previous,probe,short)
        with patch.object(core.op,'model',partial(bridge.model,layer=info['layer'])):
            if mode=='preflight':
                return preflight(out,info,cache,short,previous)
            setup=read(out/'setup.json')
            assert all(setup[k]==v for k,v in info.items())
            if mode=='summarize':
                return summarize(out,previous)
            assert f'{arm}-{seed}' in setup['records']
            if mode=='fit':
                return core.fit(out,arm,seed,short,cache,info)
            assert mode in ('evaluate','verify')
            core.evaluate(out,arm,seed,cache,prior,info,mode=='verify')
            scope(out,arm,seed,prior,mode=='verify')


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:-2]),int(sys.argv[-2]),sys.argv[-1])
