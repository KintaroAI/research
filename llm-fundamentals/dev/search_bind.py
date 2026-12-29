"""F184. Qualify two dense readers for distant counterfactual retrieval."""
from pathlib import Path
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

import crossed_graph as graph
import search_records as rec
import search_routes as audit
from crossed_graph import digest, write

SPEC=audit.HERE.parent/'tasks/00172-search-bind.json'
SEEDS=(1461,1462)


class FinalStep(graph.Step):
    """Supervise only the answer after the two-byte question."""
    def compute(self):
        self.opt.zero_grad(set_to_none=True)
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda',dtype=torch.bfloat16):
            logits=self.model(self.batch[:,:-1],last=True)
            value=F.cross_entropy(logits.float(), self.batch[:,-1])
        value.backward()
        norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.)
        self.opt.step()
        return torch.stack((value.detach(),norm.detach()))


def training_model(archive,seed):
    return audit.frozen(archive,seed).requires_grad_(True).train()


def array(x):
    return torch.as_tensor(x,dtype=torch.long,device='cuda')


def bind(cache,archive):
    assert audit.load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    assert torch.cuda.device_count()==1 and '4090' in torch.cuda.get_device_name()
    assert torch.get_float32_matmul_precision()=='highest'
    val=audit.inputs(cache,archive)
    data=rec.dataset()
    meta=dict(spec_sha256=digest(SPEC),weights={str(k):audit.WEIGHTS[k] for k in SEEDS},
        stream=audit.STREAM['validation'],inputs=list(map(rec.digest,data)),
        device=torch.cuda.get_device_name(),torch=str(torch.__version__),
        code=audit.sources('search_records','search_bind','search_routes','crossed',
                          'crossed_graph','story_normalized','check_story_depth'))
    return data,meta,val


@torch.no_grad()
def check_base(model,val):
    x=array(val[:8193])
    z=model(x[:-1][None])
    return float(F.cross_entropy(z[0],x[1:])/np.log(2))


def check_steps(archive,seed,val,x):
    a,b=[training_model(archive,seed) for _ in range(2)]
    loss=check_base(a,val)
    steps=[FinalStep(model,x[0],graph=use) for model,use in ((a,True),(b,False))]
    first=graph.flat(a).clone()
    assert torch.equal(first,graph.flat(b))
    worst,change=0.,0.
    for i,(batch,rate) in enumerate(zip(x,[.0001,0.,.0003],strict=True)):
        before=graph.flat(a).clone()
        r=torch.tensor(rate,device='cuda')
        y,z=[s(batch,r).clone() for s in steps]
        assert torch.isfinite(y).all() and torch.isfinite(z).all()
        for step in steps:
            assert torch.equal(batch,step.batch) and torch.equal(step.lr,r)
            assert all(int(state['step'])==i+1 for state in step.opt.state.values())
        assert torch.equal(before,graph.flat(a))==(rate==0)
        worst=max(worst,float(abs(y[0]-z[0])))
        change=max(change,float(abs(graph.flat(a)-graph.flat(b)).max()))
    return (loss,worst,change,float(abs(graph.flat(a)-first).max()))


def preflight(data,archive,val):
    # Separate copies from the later fit, different minibatches and rates.
    samples=array(data[0].reshape(-1,8,2049)[[0,480,960]])
    rows=[]
    for seed in SEEDS:
        rows.append(check_steps(archive,seed,val,samples))
        print(seed,'base, loss diff, weight diff, movement',rows[-1],flush=True)
    loss,delta,change,movement=np.asarray(rows).T
    for x in data[1:]:
        ans=rec.parse(x)
        dummy=rec.erase(x)[:,0]
        assert rec.measure(dummy,ans)['whole']==0
        masked=rec.erase(x).reshape(96,4,-1)
        assert np.all(masked[:,0,:-1]==masked[:,2,:-1]) and np.all(masked[:,0,-1]!=masked[:,2,-1])
    assert loss.max()<1 and movement.min()>.0001 and delta.max()<=.01 and change.max()<=.0001
    vals=[(0,2),(0,19968),(0,192),(0,192),(loss.max(),16384),(0,192),(movement.min(),2),
          (delta.max(),6),(change.max(),6),(0,6)]
    spec=audit.load(SPEC)
    return [dict(metric=g['metric'],group=g['group'],value=float(v),count=n)
        for g,(v,n) in zip(spec['input']+spec['control']+spec['measurement'],vals,strict=True)]


@torch.no_grad()
def scores(model,rows,mode='Full'):
    kind=model.kind
    if mode=='Local':
        model.kind='local'  # The F143 local control includes empty padding slots.
    x=array(rec.erase(rows) if mode=='Erased' else rows)
    try:
        y=torch.cat([model(z[:,:-1],last=True) for z in x.split(8)])
    finally:
        model.kind=kind
    assert torch.isfinite(y).all()
    return y.cpu().numpy()


def readout(z,y):
    ans=rec.measure(z.argmax(-1),y)
    return dict(ans,logits=rec.digest(z))


def fit(out,archive,seed,data):
    train,valid,report=data
    initial=training_model(archive,seed)
    batches=array(train.reshape(-1,rec.B,2049))
    rates=torch.arange(1,rec.UPDATES+1,device='cuda').clamp(max=80).float()*(.0003/80)
    start=time.monotonic()
    tags=rec.parse(valid)
    validation={'0':readout(scores(initial,valid),tags)}
    step=FinalStep(initial,batches[0])
    history=torch.zeros((len(batches),2),device='cuda')
    for i,(x,r) in enumerate(zip(batches,rates,strict=True),start=1):
        history[i-1].copy_(step(x,r))
        if i%480==0:
            assert torch.isfinite(history[:i]).all()
            assert all(int(s['step'])==i for s in step.opt.state.values())
            perf=readout(scores(initial,valid),tags)
            validation[str(i)]=perf
            print(seed,i,'last 80 loss',round(float(history[i-80:i,0].mean()),5),
                  'validation',perf['bands'],perf['whole'],round(time.monotonic()-start,2),'s',flush=True)
    target=out/f'bind-{seed}.pt'
    torch.save(initial.state_dict(),target)
    np.save(out/f'train-{seed}.npy',history.cpu().numpy())
    return validation


def restore(out,archive,seed):
    model=audit.frozen(archive,seed)
    model.load_state_dict(torch.load(out/f'bind-{seed}.pt',map_location='cuda',weights_only=True))
    assert model.kind=='dense' and all(len(block.qkv._forward_hooks)==1 for block in model.layers)
    return model


def trial(out,archive,data,seed,verify):
    if verify:
        validation=audit.load(out/'scores.json')['seeds'][str(seed)]['validation']
        assert readout(scores(audit.frozen(archive,seed),data[1]),rec.parse(data[1]))==validation['0']
    else:
        validation=fit(out,archive,seed,data)
    model=restore(out,archive,seed)
    assert validation['2400']==readout(scores(model,data[1]),rec.parse(data[1]))
    labels=rec.parse(data[2])
    results={}
    for mode in ('Full','Erased','Local'):
        z=scores(model,data[2],mode)
        name=out/f'{seed}-{mode}.npy'
        if verify:
            np.testing.assert_array_equal(z,np.load(name))
        else:
            np.save(name,z)
        if mode!='Full':
            # Swapping the two values is invisible in each control.
            np.testing.assert_array_equal(z.reshape(96,4,256)[:,:2],z.reshape(96,4,256)[:,2:])
        results[mode]=readout(z,labels)
        print(seed,mode,results[mode]['bands'],results[mode]['whole'],results[mode]['decoy'],flush=True)
    hist=out/f'train-{seed}.npy'
    info=np.load(hist)
    assert info.shape==(rec.UPDATES,2) and np.isfinite(info).all()
    passed=results['Full']['passed'] and results['Erased']['whole']==results['Local']['whole']==0
    return dict(sha=digest(out/f'bind-{seed}.pt'),training=digest(hist),
                validation=validation,report=results,passed=passed)


def main(mode,out,cache,archive):
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    torch.use_deterministic_algorithms(True)
    data,meta,val=bind(cache,archive)
    out.mkdir(exist_ok=True,parents=True)
    f=out/'setup.json'
    if mode=='preflight':
        write(f,dict(meta,observations=preflight(data,archive,val)))
        return
    assert mode in ('run','verify') and all(audit.load(f)[k]==v for k,v in meta.items())
    results={str(s):trial(out,archive,data,s,mode=='verify') for s in SEEDS}
    passes=sum(r['passed'] for r in results.values())
    result=dict(setup=digest(f),seeds=results,decision=('negative','inconclusive','success')[passes])
    if mode=='verify':
        assert audit.load(out/'scores.json')==result
    write(out/('verified.json' if mode=='verify' else 'scores.json'),result)
    print(mode,result['decision'])


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
