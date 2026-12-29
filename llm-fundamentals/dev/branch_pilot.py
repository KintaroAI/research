"""F201. The full F157 schedule and examples with a deterministic change of reader."""
import gc
import math
from pathlib import Path
import sys
import time

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
import branch_cost as op
import tree_long as native
from crossed_graph import Step, flat, digest, write
from story_corpus import fingerprint

SPEC = op.cost.HERE.parent/'tasks/00189-branch-pilot.json'
base, read = native.base, native.read
ARMS = ('Dense', 'Key', 'Tree', 'TreeRandom', 'Tree2')
STOP = 6000
SEED = 1461
CHECKS = (500, 1200, 3000, STOP)


def inputs(cache, old, timing):
    q = op.cost.f156.qualified(157, old)
    assert q['shape'] == [2, 8192] and q['torch'] == torch.__version__
    assert read(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    assert read(timing/'verified.json')['decision'] == 'success'
    setup = read(timing/'setup.json')
    assert setup['initial'] == q['fits']['Tree']['initial']
    assert setup['device']['name'] == torch.cuda.get_device_name()
    assert setup['source'] == digest(old/'setup.json')
    for k in ('train','validation'):
        assert digest(cache/(k+'.bin')) == q['corpus'][k]['sha']
    for k,v in setup['code'].items():
        assert digest(op.cost.HERE/(k+'.py')) == v
    _,draw = base.draws(SEED)
    assert draw == q['draws'][str(SEED)]
    native.schedule()
    return dict(spec_sha256=digest(SPEC), source=op.search_routes.sources(
                'branch_pilot','branch_tree','tree_long','story_depth','branch_cost',
                'normalized_stories','crossed_graph','story_normalized','story_long'),
                draws=q['draws'], rate=q['rate_sha'], bigram=q['corpus']['bigram'],
                initial=setup['initial'], device=setup['device'], torch=str(torch.__version__),
                old=digest(old/'setup.json'), timing=digest(timing/'verified.json'))


def save(step, path, info):
    base.store(dict(info=info, model=step.model.state_dict(),
                    optimizer=[step.opt.state[p] for p in step.model.parameters()]), path)


def same_buffers(a,b):
    for p,q in zip(a.model.parameters(),b.model.parameters(),strict=True):
        if not torch.equal(p,q):
            return False
        x,y = a.opt.state[p],b.opt.state[q]
        if x.keys()!=y.keys() or any(not torch.equal(x[k],y[k]) for k in x):
            return False
    return True


def check(arm, evidence, data, valid, path):
    m = op.model(arm, SEED)
    start = flat(m)
    initial = fingerprint(start.cpu().numpy())
    idx,draw = base.draws(SEED)
    rates = base.rates()
    errors = int(initial != evidence['initial'] or start.numel()!=3215872)
    causal = max(base.prefix_test(m, valid[:2,:-1].long()))
    step = Step(m, data[idx[0]])
    for i in range(100):
        step(data[idx[i]], rates[i])
    assert op.cost.counters(step,100)
    info = dict(elapsed=[0.], seed=SEED, source=evidence['source'], draw_sha=draw)
    save(step,path,info)
    new = Step(op.model(arm,SEED),data[idx[0]])
    assert base.restore(new,path,evidence) == info
    x,y = [s(data[idx[100]],rates[100]) for s in (step,new)]
    ok = (torch.equal(x,y) and torch.isfinite(x).all() and same_buffers(step,new)
          and all(op.cost.counters(s,101) for s in (step,new)))
    path.unlink()
    return dict(errors=errors, restore=int(not ok), causal=causal,
                movement=float((flat(m)-start).norm()), initial=initial, draw=draw)


def preflight(out, evidence, data, valid):
    rows = {}
    for arm in ARMS:
        rows[arm] = check(arm,evidence,data,valid,out/'probe.pt')
        print(arm,rows[arm],flush=True)
        gc.collect()
    z = torch.zeros((1,256,256),device='cuda')
    y = torch.arange(256,device='cuda')[None]
    errors = float((base.score(z,y)[0]-8).abs().max())
    obs = []
    for metric,group,key,func in [('errors','inputs','errors',sum),
                                  ('errors','restore','restore',sum),
                                  ('max','causal','causal',max),
                                  ('min','movement','movement',min)]:
        obs.append(dict(metric=metric,group=group,value=func(x[key] for x in rows.values()),count=len(rows)))
    obs.append(dict(metric='max',group='uniform',count=256,value=errors))
    write(out/'setup.json',dict(**evidence, fits=rows, observations=obs))


def advance(step, train, idx, rates, meter, end):
    torch.cuda.synchronize()
    tick=time.perf_counter()
    for j in range(100):
        i=end-100+j
        meter[j].copy_(step(train[idx[i]],rates[i]))
    torch.cuda.synchronize()
    seconds=time.perf_counter()-tick
    if not torch.isfinite(meter).all():
        raise FloatingPointError(f'nonfinite at step {end}')
    assert op.cost.counters(step,end)
    return seconds,meter.mean(0).tolist()


def fit(out, arm, seed, evidence, train, valid, stop=STOP, source=None, checks=CHECKS):
    name=f'{arm}-{seed}'
    path=out/(name+'-resume.pt')
    torch.cuda.reset_peak_memory_stats()
    model=op.model(arm,seed)
    idx,draw=base.draws(seed)
    assert draw==evidence['draws'][str(seed)]
    rates=base.rates()
    step=Step(model,train[idx[0]])
    if path.exists() or source:
        info=base.restore(step,path if path.exists() else source,evidence)
        assert info['arm']==arm and info['seed']==seed
        assert len(info['elapsed'])*100<=stop
    else:
        assert not (out/(name+'.json')).exists()
        info=dict(arm=arm,seed=seed,source=evidence['source'],draw_sha=draw,
                  elapsed=[],trace=[],validation=[dict(step=0,**base.evaluate(model,valid))])
    meter=torch.zeros(100,2,device='cuda')
    for end in range(len(info['elapsed'])*100+100,stop+1,100):
        seconds,row=advance(step,train,idx,rates,meter,end)
        info['elapsed'].append(seconds)
        info['trace'].append(row)
        if end in checks:
            obs=dict(step=end,**base.evaluate(model,valid))
            info['validation'].append(obs)
            print(name,round(sum(info['elapsed']),2),obs,flush=True)
        if end in checks or end%5000==0 or end==stop:
            save(step,path,info)
            write(out/(name+'-progress.json'),info)
    assert op.cost.counters(step,stop)
    write(out/(name+'.json'),dict(**info,seconds=sum(info['elapsed']),
          peak_mib=torch.cuda.max_memory_allocated()/2**20, resume_sha=digest(path)))


def measure(logits, targets):
    z=logits.double()
    return ((z.logsumexp(-1)-z.gather(-1,targets.unsqueeze(-1)).squeeze(-1))/math.log(2),
            (z.argmax(-1)==targets).double())


@torch.no_grad()
def recount(m, valid):
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        rows=[]
        for x in valid.long().split(2):
            rows.append(measure(m(x[:,:-1]),x[:,1:]))
        bits,hits=(torch.cat(item) for item in zip(*rows))
    return dict(bpb=float(bits.mean()),edge=float(bits[:,::1].view(-1,128)[:,:16].mean()),
                accuracy=float(hits.mean()))


def verdict(rows,bigram):
    baseline=rows['Dense']
    return {arm:dict(**r,speed=baseline['seconds']/r['seconds'],
                         learned=r['bpb']<bigram and r['bpb']<=baseline['bpb']+.15,
                         fast=baseline['seconds']>=1.25*r['seconds'])
            for arm,r in rows.items()}


def verify(out, evidence, valid):
    rows={}
    for arm in ARMS:
        prefix=f'{arm}-{SEED}'
        row=read(out/(prefix+'.json'))
        path=out/(prefix+'-resume.pt')
        assert digest(path)==row['resume_sha']
        state=torch.load(path,map_location='cpu',weights_only=True)
        assert all(row[k]==v for k,v in state['info'].items())
        assert all(int(s['step'])==STOP for s in state['optimizer'])
        assert row['draw_sha']==evidence['draws'][str(SEED)]
        assert row['source']==evidence['source'] and row['arm']==arm and row['seed']==SEED
        assert len(row['elapsed'])==len(row['trace'])==STOP//100
        assert sum(row['elapsed'])==row['seconds'] and min(row['elapsed'])>0
        assert [v['step'] for v in row['validation']]==[0,*CHECKS]
        m=op.model(arm,SEED)
        m.load_state_dict(state['model'])
        scores=recount(m.eval(),valid)
        diffs={k:abs(row['validation'][-1][k]-v) for k,v in scores.items()}
        assert max(diffs.values())<1e-6, diffs
        rows[arm]=dict(**scores,seconds=row['seconds'],diffs=diffs)
    rows=verdict(rows,evidence['bigram'])
    success=all(r['learned'] and (k=='Dense' or r['fast']) for k,r in rows.items())
    write(out/'verified.json',dict(rows=rows,success=success))
    print(rows,success)


def main(mode,out,cache,old,timing):
    assert __debug__ and tuple(sorted(ARMS))==tuple(sorted(op.ARMS))
    torch.use_deterministic_algorithms(True)
    out.mkdir(exist_ok=True,parents=True)
    with native.native():
        evidence=inputs(cache,old,timing)
        valid=base.rows(cache,'validation')
        assert valid.shape==(64,8193)
        if mode!='preflight':
            setup=read(out/'setup.json')
            assert all(setup[k]==v for k,v in evidence.items())
        if mode=='verify':
            return verify(out,evidence,valid)
        data=base.rows(cache,'train')
        assert data.shape==(200000,8193)
        if mode=='preflight':
            return preflight(out,evidence,data,valid)
        assert mode=='run'
        for arm in ARMS:
            fit(out,arm,SEED,evidence,data,valid)
            gc.collect()
            torch.cuda.empty_cache()


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
