"""F202. Paired name recall on qualified 100,000-step F201 variants."""
import gc
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

import branch_pilot as pilot
import tree_recall as names
from crossed_graph import digest, write, Step, flat

SPEC = names.audit.HERE.parent/'tasks/00190-branch-long.json'
ARMS = pilot.ARMS
CORE = ('Dense','Key','TreeRandom')
SEEDS = (1461,1462)
CARDS = {1461:'4090',1462:'3090'}
STOP = 100000
CHECKS = tuple(range(10000,STOP+1,10000))
base, op, read = pilot.base, pilot.op, pilot.read


def inputs(cache,old,timing,prior,recall,small):
    assert read(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    f = op.cost.f156.qualified(157,old)
    assert f['torch']==torch.__version__ and f['shape']==[2,8192]
    p = read(small/'setup.json')
    assert p['spec_sha256']==digest(pilot.SPEC) and p['draws']==f['draws']
    assert p['timing']==digest(timing/'verified.json') and p['old']==digest(old/'setup.json')
    assert read(small/'verified.json')['success'] and p['rate']==f['rate_sha']
    assert all(digest(names.audit.HERE/(k+'.py'))==v for k,v in p['source'].items())
    assert p['source']==op.search_routes.sources(*p['source'].keys())
    f195=read(recall/'verified.json')
    assert f195['setup']==digest(recall/'setup.json')
    medium=read(recall/'setup.json')['medium']
    for seed in SEEDS:
        assert base.draws(seed)[1]==p['draws'][str(seed)]
    for split in ('train','validation','report'):
        assert digest(cache/(split+'.bin'))==f['corpus'][split]['sha']
    pilot.native.schedule()
    return dict(spec_sha256=digest(SPEC), pilot=digest(small/'verified.json'),
                sources=op.search_routes.sources('branch_long','tree_recall','story_name','check_story_name'),
                control=min(r['both'] for r in medium.values()),
                recall=digest(recall/'verified.json'), prior=digest(prior/'verified.json'),
                **{k:p[k] for k in ('source','draws','rate','bigram','torch')})


def probe(prior):
    rows,x=names.fixtures(prior)
    return rows[names.MAIN],x[names.MAIN]


def device(seed):
    assert CARDS[seed] in torch.cuda.get_device_name()
    return op.cost.device(torch.cuda.get_device_name())


def pilot_path(small,arm):
    name=f'{arm}-1461'
    path=small/(name+'-resume.pt')
    assert digest(path)==read(small/(name+'.json'))['resume_sha']
    return path


def control(out,seed,arm,small,training,valid,evidence):
    idx,draw=base.draws(seed)
    rates=base.rates()
    m=op.model(arm,seed)
    initial=pilot.fingerprint(flat(m).cpu().numpy())
    step=Step(m,training[idx[0]])
    delta=0.
    if seed==1461:
        row=read(small/(arm+'-1461.json'))
        assert row['draw_sha']==draw and row['source']==evidence['source']
        info=base.restore(step,pilot_path(small,arm),evidence)
        assert info['validation']==row['validation'] and info['arm']==arm
        assert op.cost.counters(step,pilot.STOP)
        observed=base.evaluate(m,valid)
        delta=max(abs(v-info['validation'][-1][k]) for k,v in observed.items())
        n=pilot.STOP
    else:
        for i in range(100):
            step(training[idx[i]],rates[i])
        assert op.cost.counters(step,100)
        n=100
        info=dict(arm=arm,source=evidence['source'],draw_sha=draw,elapsed=[0.],seed=seed)
    phi=flat(m)
    causal=max(base.prefix_test(m,valid[:2,:-1].long()))
    tmp=out/f'restore-{seed}.pt'
    pilot.save(step,tmp,info)
    fresh=Step(op.model(arm,seed),training[idx[0]])
    assert base.restore(fresh,tmp,evidence)==info
    tmp.unlink()
    x,y=[s(training[idx[n]],rates[n]) for s in (step,fresh)]
    ok=(torch.equal(x,y) and pilot.same_buffers(step,fresh) and torch.isfinite(x).all()
        and all(op.cost.counters(s,n+1) for s in (step,fresh)))
    return dict(initial=initial,draw=draw,restore=int(not ok),causal=causal,
                movement=float((flat(m)-phi).norm()),pilot=delta)


def devices(out,seed,small,cache,prior,evidence):
    meta=device(seed)
    rows,x=probe(prior)
    assert len(rows)==128 and x.shape==(128,2,2,8192)
    training=base.rows(cache,'train')
    valid=base.rows(cache,'validation')
    assert training.shape==(200000,8193) and valid.shape==(64,8193)
    records={}
    for arm in ARMS:
        r=control(out,seed,arm,small,training,valid,evidence)
        records[arm]=r
        print(seed,arm,r,flush=True)
        gc.collect()
    write(out/f'device-{seed}.json',dict(**evidence,device=meta,records=records))


def preflight(out,evidence):
    obs=[]
    cards={}
    rows=[]
    for seed in SEEDS:
        data=read(out/f'device-{seed}.json')
        assert all(data[k]==v for k,v in evidence.items())
        items=data['records']
        assert set(items)==set(ARMS)
        rows.extend(dict(r,errors=int(r['initial']!=items['Dense']['initial'] or
                           r['draw']!=evidence['draws'][str(seed)])) for r in items.values())
        cards[str(seed)]=data['device']
    for metric,group,key,opfn in [('errors','inputs','errors',sum),
                                   ('errors','restore','restore',sum),
                                   ('max','causal','causal',max),
                                   ('min','movement','movement',min)]:
        obs.append(dict(metric=metric,group=group,value=opfn(r[key] for r in rows),count=len(rows)))
    obs.extend([dict(metric='max',group='pilot',value=max(r['pilot'] for r in rows[:5]),count=5),
                dict(metric='min',group='dense',value=evidence['control'],count=2)])
    print(obs)
    write(out/'setup.json',dict(**evidence,cards=cards,observations=obs))


def fit(out,arm,seed,small,cache,evidence):
    source=pilot_path(small,arm) if seed==1461 else None
    checks=tuple(sorted(set(CHECKS+(pilot.CHECKS if seed==1462 else ()))))
    train=base.rows(cache,'train')
    valid=base.rows(cache,'validation')
    # Use the F201 loop verbatim to reach the first gate, then resume in place.
    path=out/f'{arm}-{seed}-resume.pt'
    if not path.exists() or len(torch.load(path,map_location='cpu',weights_only=True)['info']['elapsed'])<100:
        pilot.fit(out,arm,seed,evidence,train,valid,10000,source,checks)
    info=torch.load(path,map_location='cpu',weights_only=True)['info']
    first=next(r for r in info['validation'] if r['step']==10000)
    assert first['bpb']<evidence['bigram'],first
    pilot.fit(out,arm,seed,evidence,train,valid,STOP,source,checks)


@torch.inference_mode()
def rescore(model,report,erase):
    total=torch.zeros(3,dtype=torch.float64,device='cuda')
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        for x in report.split(2):
            z=x.long()
            bits,hits=pilot.measure(model(z[:,:-1],erase=erase),z[:,1:])
            total+=torch.stack((bits.sum(),bits.view(-1,128)[:,:16].sum()*8,hits.sum()))
    return dict(zip(('bpb','edge','accuracy'),(total/(1024*8192)).tolist()))


@torch.inference_mode()
def evaluate(out,arm,seed,cache,prior,evidence,verify):
    name=f'{arm}-{seed}'
    row=read(out/(name+'.json'))
    path=out/(name+'-resume.pt')
    assert digest(path)==row['resume_sha']
    state=torch.load(path,map_location='cpu',weights_only=True)
    assert all(row[k]==v for k,v in state['info'].items())
    assert all(int(s['step'])==STOP for s in state['optimizer'])
    assert row['arm']==arm and row['seed']==seed
    assert row['draw_sha']==evidence['draws'][str(seed)] and row['source']==evidence['source']
    assert [r['step'] for r in row['validation']]==[0,*pilot.CHECKS,*CHECKS]
    assert len(row['elapsed'])==len(row['trace'])==1000 and min(row['elapsed'])>0
    assert abs(row['seconds']-sum(row['elapsed']))<1e-9
    m=op.model(arm,seed)
    m.load_state_dict(state['model'])
    m.eval()
    report=base.rows(cache,'report')
    assert report.shape==(1024,8193)
    rows,x=probe(prior)
    results=dict(name=name,checkpoint=row['resume_sha'],seconds=row['seconds'])
    if verify:
        saved=read(out/(name+'-scores.json'))
    for erase in ([False] if arm=='Dense' else [False,True]):
        k='erased' if erase else 'intact'
        if verify:
            loss=rescore(m,report,erase)
            raw=names.audit.log_scores(m,rows,x.numpy(),erase,'cuda')
            expected=saved[k]
            np.testing.assert_allclose(raw,expected['scores'],atol=1e-6,rtol=0)
            assert all(abs(loss[key]-value)<=1e-6 for key,value in expected['report'].items())
            assert expected['measure']==names.measure(np.array(expected['scores']),rows)
        else:
            loss=base.evaluate(m,report,erase)
            raw=names.probe.score(m,rows,x,erase=erase)
        assert np.isfinite(raw).all()
        results[k]=dict(report=loss,scores=raw.tolist(),measure=names.measure(raw,rows))
        print(name,k,loss,results[k]['measure'],round(row['seconds'],2),flush=True)
    if verify:
        assert all(results[k]==saved[k] for k in ('name','checkpoint','seconds'))
        results['saved']=digest(out/(name+'-scores.json'))
    write(out/(name+('-verified.json' if verify else '-scores.json')),results)


def hits(x):
    s=np.array(x['scores'])
    return (s[:,0,0]>s[:,0,1]) & (s[:,1,1]>s[:,1,0])


def comparison(a,b):
    d=hits(a).astype(float)-hits(b)
    ix=np.random.default_rng(202).integers(0,len(d),(5000,len(d)))
    return dict(gain=float(d.mean()),ci=np.percentile(d[ix].mean(1),[2.5,97.5]).tolist())


def judge(fits):
    dense=fits['Dense']
    control=dense['intact']['measure']['both']
    if control<80:
        return dict(control=control,decision='inconclusive')
    summary={}
    for arm,r in fits.items():
        if arm=='Dense':
            continue
        z=r['intact']
        k=z['measure']
        effect=comparison(z,r['erased'])
        random=comparison(z,fits['TreeRandom']['intact'])
        speed=dense['seconds']/r['seconds']
        test=dict(fast=speed>=1.25, loss=z['report']['bpb']<=dense['intact']['report']['bpb'],
                  recall=k['both']>=.8*control, shift=k['median']>0, erased=effect['ci'][0]>0)
        summary[arm]=dict(gates=test,speed=speed,erasure=effect,random=random,passes=all(test.values()))
    return dict(control=control,comparisons=summary,
                decision='success' if summary['Key']['passes'] else 'negative')


def summarize(out):
    summaries={}
    for seed in SEEDS:
        fits={}
        for arm in ARMS:
            name=f'{arm}-{seed}'
            path=out/(name+'-verified.json')
            if path.exists():
                assert digest(out/(name+'-scores.json'))==read(path)['saved']
                fits[arm]=read(out/(name+'-scores.json'))
        assert all(k in fits for k in (ARMS if seed==1461 else CORE))
        summaries[str(seed)]=judge(fits)
    decisions=[v['decision'] for v in summaries.values()]
    result='inconclusive' if 'inconclusive' in decisions else ('success' if set(decisions)=={'success'} else 'negative')
    specific=all(s.get('comparisons',{}).get('Key',{}).get('random',{}).get('ci',[0])[0]>0
                 for s in summaries.values())
    print(result,specific,summaries)
    write(out/'verified.json',dict(seeds=summaries,decision=result,key_gain=specific))


def main(mode,out,cache,old,timing,prior,recall,small,seed,arm):
    assert __debug__ and seed in SEEDS and arm in ARMS
    torch.use_deterministic_algorithms(True)
    out.mkdir(exist_ok=True,parents=True)
    with pilot.native.native():
        evidence=inputs(cache,old,timing,prior,recall,small)
        if mode=='device':
            return devices(out,seed,small,cache,prior,evidence)
        if mode=='preflight':
            return preflight(out,evidence)
        gate=read(out/'setup.json')
        assert all(gate[k]==v for k,v in evidence.items())
        if mode=='summarize':
            return summarize(out)
        assert device(seed)==gate['cards'][str(seed)]
        if mode=='fit':
            return fit(out,arm,seed,small,cache,evidence)
        assert mode in ('evaluate','verify')
        evaluate(out,arm,seed,cache,prior,evidence,mode=='verify')


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:-2]),int(sys.argv[-2]),sys.argv[-1])
