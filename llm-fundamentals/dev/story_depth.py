"""F146. Equal-exposure and equal-time TinyStories training."""
from pathlib import Path
import gc
import json
import math
import sys
import time

import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

from crossed import Reader
from crossed_graph import Step, digest, flat, write
from story_corpus import prepare, check, fingerprint

SPEC = Path(__file__).resolve().parents[1]/'tasks/00134-story-depth.json'
ARMS = ('Dense','Cross','Tree','Exact','Local','Small')
FITS = ('Dense-1461','Cross-1461','Cross-1462','Dense-1462') + tuple(
    f'{a}-{s}' for a in ARMS[2:] for s in (1461,1462))
B,T,STEPS = 8,2048,100000


def sources():
    return {n:digest(Path(__file__).with_name(n+'.py'))
            for n in ('crossed','crossed_graph','story_corpus','story_depth')}


def reader(arm,seed):
    torch.manual_seed(seed)
    model = Reader('Cross' if arm=='Exact' else arm)
    if arm=='Exact':
        model.kind='dense'
    return model.cuda()


def rows(cache, split):
    path = cache/(split+'.bin')
    raw = torch.from_file(str(path), shared=False, size=path.stat().st_size, dtype=torch.uint8)
    return raw.cuda().unfold(0,T+1,T)


def draws(seed):
    shuffled = torch.randperm(B*STEPS,generator=torch.Generator().manual_seed(seed))
    return shuffled.view(STEPS,B).cuda(),fingerprint(shuffled.numpy())


def rates():
    s=torch.arange(1,STEPS+1,dtype=torch.float64)
    anneal=.00015+.000675*(1+torch.cos(math.pi*(s-70000)/30000))
    return torch.where(s<=70000,.0015*torch.clamp(s/1000,max=1),anneal).float().cuda()


def score(logits,targets):
    ce = F.cross_entropy(logits.flatten(0,1).float(),targets.flatten(),reduction='none')
    return ce.double().view_as(targets)/math.log(2), logits.argmax(-1)==targets


@torch.no_grad()
def evaluate(m,data,erase=False):
    chunks=[]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
        for batch in data.split(B):
            batch=batch.long()
            chunks.append(score(m(batch[:,:-1], erase=erase),batch[:,1:]))
    bits,correct=(torch.cat(part) for part in zip(*chunks))
    return dict(bpb=bits.mean().item(),edge=bits.reshape(-1,128)[:,:16].mean().item(),
                accuracy=correct.double().mean().item())


@torch.no_grad()
def check_scorer(data):
    hits=bad=0
    error=0.
    for batch in data.split(B):
        y=batch[:,1:].long()
        logits=torch.zeros(*y.shape,256,device='cuda')
        bits,_=score(logits,y)
        error=max(error,float((bits-8.).abs().max()))
        logits.scatter_(-1,y.unsqueeze(-1),30.)
        bits,ok=score(logits,y)
        hits+=int((ok & (bits<1e-5)).sum())
        bits,ok=score(logits.roll(1,-1),y)
        bad+=int((ok | (bits<20.)).sum())
    return hits,bad,error


@torch.no_grad()
def prefix_test(m,x):
    errors=[]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
        z=m(x)
        for cut in (127,128,1025):
            xp=x.clone()
            xp[:,cut:]=(xp[:,cut:]+51)%256
            errors.append((m(xp)[:,:cut]-z[:,:cut]).abs().max().item())
    return errors


def qualify(arm,train,indices):
    model=reader(arm,1461)
    reference=reader(arm,1461)
    start=flat(model)
    rates_gpu=rates()
    first=train[indices[0]]
    future=prefix_test(model,first[:,:-1].long())
    trial=Step(model,first)
    eager=Step(reference,first,False)
    assert torch.equal(start,flat(model))
    errors=0
    losses=[]
    for i in range(8):
        x=train[indices[i]]
        lr=rates_gpu[i]
        result=trial(x,lr)
        other=eager(x,lr)
        assert torch.isfinite(result).all() and torch.isfinite(other).all()
        losses.append([result[0].item(),other[0].item()])
        errors+=int(not torch.equal(x.long(),trial.batch) or not torch.equal(lr,trial.lr))
        errors+=int(any(v['step'].item()!=i+1 for v in trial.opt.state.values()))
    shift=(flat(reference)-start).norm().item()
    assert shift>0
    return dict(relative=(flat(reference)-flat(model)).norm().item()/shift,errors=errors,
                losses=losses,future=future,initial=fingerprint(start.cpu().numpy()))


def setup(out,cache):
    out.mkdir(exist_ok=True,parents=True)
    assert not (out/'setup.json').exists()
    obs=[]
    def add(metric,group,value,count):
        obs.append(dict(metric=metric,group=group,value=value,count=count))
    data=check(cache)
    add('split overlap','documents and target rows',data['overlaps'],4352)
    add('byte errors','inputs and shifts',data['shift_errors'],B*T*STEPS)
    train=rows(cache,'train')
    report=rows(cache,'report')
    n=report.size(0)*T
    yes,no,err=check_scorer(report)
    add('accuracy','oracle',yes/n,n)
    add('accuracy','rotated',no/n,n)
    add('bits','bigram',data['bigram'],n)
    add('error','eight uniform bits',err,n)
    evidence={}
    idx,_=draws(1461)
    for arm in ARMS:
        evidence[arm]=qualify(arm,train,idx)
        print(arm,evidence[arm],flush=True)
        gc.collect()
    assert evidence['Cross']['initial']==evidence['Local']['initial']==evidence['Exact']['initial']
    assert evidence['Dense']['initial']==evidence['Tree']['initial']
    add('future edit','causal',max(max(r['future']) for r in evidence.values()),len(ARMS)*3)
    add('relative','displacement',max(r['relative'] for r in evidence.values()),len(ARMS))
    add('errors','optimizer and data',sum(r['errors'] for r in evidence.values()),len(ARMS)*8)
    print(obs)
    write(out/'setup.json',dict(spec_sha256=digest(SPEC),observations=obs,corpus=data,
            fits=evidence,torch=torch.__version__,gpu=torch.cuda.get_device_name(),source=sources(),
            draws={s:draws(s)[1] for s in (1461,1462)}))


def store(state,dst):
    temp=dst.with_suffix('.work')
    torch.save(state,temp)
    temp.replace(dst)


def restore(step,path,evidence):
    """Copy moments into captured buffers, avoiding changes to device pointers."""
    saved=torch.load(path,map_location='cpu',weights_only=True)
    info=saved['info']
    assert info['source']==evidence['source'] and info['draw_sha']==evidence['draws'][str(info['seed'])]
    step.model.load_state_dict(saved['model'])
    for p,value in zip(step.model.parameters(),saved['optimizer'],strict=True):
        for key,buf in step.opt.state[p].items():
            buf.copy_(value[key])
        assert int(step.opt.state[p]['step'])==len(info['elapsed'])*100
    return info


def learn(out,name,train,valid,report,evidence):
    arm,seed=name.split('-')
    seed=int(seed)
    final=out/(name+'.json')
    interrupted=out/(name+'-resume.pt')
    if final.exists():
        assert (out/(name+'-final.pt')).is_file()
        print('Already complete',name)
        return
    torch.cuda.reset_peak_memory_stats()
    model=reader(arm,seed)
    idx,draw_sha=draws(seed)
    assert evidence['draws'][str(seed)]==draw_sha
    schedule=rates()
    step=Step(model, train[idx[0]])
    info=dict(arm=arm,seed=seed,source=sources(),params=sum(w.numel() for w in model.parameters()),
              draw_sha=draw_sha,elapsed=[],validation=[],clock={},trace=[])
    if interrupted.exists():
        info=restore(step,interrupted,evidence)
        assert info['arm']==arm and info['seed']==seed
    else:
        info['validation'].append(dict(step=0,**evaluate(model,valid)))
    print(name,'start',info['validation'][-1],flush=True)
    seconds=info['elapsed'][-1] if info['elapsed'] else 0.
    meter=torch.zeros(100,2,device='cuda')
    for base in range(len(info['elapsed'])*100,STEPS,100):
        torch.cuda.synchronize()
        tick=time.perf_counter()
        for j in range(100):
            i=base+j
            meter[j].copy_(step(train[idx[i]],schedule[i]))
        torch.cuda.synchronize()
        seconds+=time.perf_counter()-tick
        n=base+100
        if not torch.isfinite(meter).all():
            raise FloatingPointError(f'{name} at {n}')
        info['elapsed'].append(seconds)
        info['trace'].append(meter.mean(0).tolist())
        save=False
        for t in range(60,361,60):
            if str(t) not in info['clock'] and seconds>=t and n<=70000:
                store(model.state_dict(),out/f'{name}-{t}.pt')
                obs=dict(step=n,seconds=seconds,**evaluate(model,report))
                info['clock'][str(t)]=obs
                save=True
                print(name,'clock',t,obs,flush=True)
        if n in (500,1200,3000,6000) or n%10000==0:
            checkpt=dict(step=n,**evaluate(model,valid))
            info['validation'].append(checkpt)
            print(name,'valid',checkpt,'seconds',round(seconds,3),flush=True)
            if n==10000 and checkpt['bpb']>evidence['corpus']['bigram']:
                raise RuntimeError('failed 10k learning control')
            save=True
        if n%2000==0:
            print(name,n,'train nats, norm',info['trace'][-1],'seconds',round(seconds,2))
        if save or n%5000==0:
            write(out/f'{name}-progress.json',info)
            store(dict(info=info, model=model.state_dict(),
                       optimizer=[step.opt.state[p] for p in model.parameters()]),interrupted)
    assert all(int(st['step'])==STEPS for st in step.opt.state.values())
    obs=dict(step=STEPS,seconds=seconds,**evaluate(model,report))
    if arm in ('Cross','Tree'):
        obs['erased_bpb']=evaluate(model,report,True)['bpb']
    info.update(final=obs,peak_MiB=torch.cuda.max_memory_allocated()/2**20)
    store(model.state_dict(),out/f'{name}-final.pt')
    write(final,info)
    print(name,'final',obs,flush=True)


def train(out,cache,names):
    evidence=json.loads((out/'setup.json').read_text())
    assert evidence['source']==sources() and evidence['spec_sha256']==digest(SPEC)
    assert evidence['gpu']==torch.cuda.get_device_name() and evidence['torch']==torch.__version__
    for k,v in prepare(cache).items():
        assert v==evidence['corpus'][k]
    train,valid,report=[rows(cache,key) for key in ('train','validation','report')]
    for name in names or FITS:
        assert name in FITS
        learn(out,name,train,valid,report,evidence)
        gc.collect()
        torch.cuda.empty_cache()


if __name__=='__main__':
    out,cache=map(Path,sys.argv[2:4])
    if sys.argv[1]=='setup':
        setup(out,cache)
    elif sys.argv[1]=='train':
        train(out,cache,sys.argv[4:])
    else:
        raise ValueError('use setup or train')
