"""F429. Repeat the same eager operator with four- and five-level trees."""
from pathlib import Path
import sys
from statistics import median

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
import triton

import recsa_kernel as first
from recsa_kernel import bench, kernel
from subword_common import HERE, digest, load, observations, stream, write

SPEC = HERE.parent/'tasks/00417-recsa-scale.json'
MODULES = first.MODULES+['recsa_scale','test_recsa_scale','audit429']
LENGTHS = (32768,65536,131072,262144)


def decision(anchor, table):
    flags = []
    for row in table:
        a = row['32768']
        if any(abs(a[k]/anchor[k]-1)>.25 for k in ('Dense','Fused')):
            return 'inconclusive',None
        flags.append([row[str(n)]['ratio']>=1.1 for n in LENGTHS])
    ok = np.array(flags)
    complete = ok[:,-2:].all(1)
    outcome = ('success' if complete.all() else
               'negative' if not ok[:,-2:].any(0).all() else 'inconclusive')
    crossing = next((v for i,v in enumerate(LENGTHS) if ok[:,i:].all()),None)
    return outcome,crossing


def sweep(tasks,reverse,measure=bench.measure):
    results = {name:[] for name in tasks}
    for fn in tasks.values():
        for _ in range(3):
            fn()
    for i in range(8):
        for name in (reversed(tasks) if (i+reverse)%2 else tasks):
            results[name].append(measure(tasks[name],1))
    return results


def summary(log):
    times = {}
    for n in LENGTHS:
        measurements = log[str(n)]
        t = {}
        for arm in ('Dense','Fused'):
            dt,mem = zip(*measurements[arm])
            assert len(dt)==8 and min(dt)>0 and min(mem)>0
            t[arm],t[arm+'peak'] = median(dt),max(mem)
        t['ratio'] = t['Dense']/t['Fused']
        times[str(n)] = t
    return times


def trace(q,keys,values,rot,record,output):
    """Independently accumulate all scores with the kernel's observed selections."""
    core = bench.core
    n = q.size(-2)
    query = torch.linspace(0,n-1,32,device='cuda').round().long()
    assert query.unique().numel()==32 and int(query[-1])==n-1
    q = q[:,:,query]
    depth = len(keys)-1
    bucket = torch.arange(keys[-1].size(-2),device='cuda').expand(*q.shape[:-1],-1)
    total = torch.zeros_like(bucket[...,0])
    scores,vals = [],[]
    maximum = 0.
    for stage in range(depth+1):
        i = depth-stage
        target = query[:,None]//8**i
        valid = bucket<=target
        distance = (valid.sum(-1,keepdim=True)-1-torch.arange(bucket.size(-1),device='cuda')).clamp_min(0)
        qr = core.rotate(q.unsqueeze(-2),rot[0][distance],rot[1][distance])
        ix = bucket.clamp_max(keys[i].size(-2)-1)
        s = (qr*core.gather(keys[i],ix)).sum(-1)/8
        kept = valid
        if i:
            parents = record[:,:,query,stage]
            opened = (bucket.unsqueeze(-1)==parents.unsqueeze(-2)).any(-1)&valid
            assert (opened.sum(-1)==valid.sum(-1).clamp_max(8)).all()
            assert ((parents==target).sum(-1)==1).all()
            kept = valid & ~opened
            hi = s.masked_fill(~kept,-torch.inf).amax(-1)
            lo = s.masked_fill(~opened | (bucket==target),torch.inf).amin(-1)
            maximum = max(maximum,float((hi-lo).max()))
            bucket = (parents.unsqueeze(-1)*8 + torch.arange(8,device='cuda')).flatten(-2)
        total += kept.sum(-1)*8**i
        vals.append(core.gather(values[i],ix))
        scores.append(s.masked_fill(~kept,-torch.inf))
    assert (total==query+1).all() and maximum<.0001
    weights = torch.cat(scores,-1).softmax(-1)
    expected = (weights[...,None]*torch.cat(vals,-2)).sum(-2)
    error = float((expected-output[:,:,query]).abs().max())
    assert error<.0001
    return dict(error=error,margin=maximum,checked=query.numel()*q.size(1),levels=depth+1)


@torch.no_grad()
def main(mode,out,f257,cache,f228,f242,f258,f415,f423):
    out.mkdir(parents=True,exist_ok=True)
    base,panel,model = first.first.inputs(SPEC,MODULES,f257,cache,f228,f242,f258)
    prior = load(f423/'verified.json')
    prev = load(f423/'setup.json')
    assert prior==load(f423/'scores.json') and prior['setup']==digest(f423/'setup.json')
    assert prior['raw']==digest(f423/'fused.npz') and prior['fidelity']
    assert prev['f415']==digest(f415/'verified.json')
    assert load(f415/'verified.json')['stages'][1]==digest(f415/'phase2.pt')
    assert all(base['code'][k]==v for k,v in prev['code'].items())
    assert prev['device_id']==base['device_id'] and triton.__version__==prev['triton']
    base.update(f423=digest(f423/'verified.json'),triton=triton.__version__)
    pools = first.first.fit.fresh().requires_grad_(False)
    pools.load_state_dict(torch.load(f415/'phase2.pt',weights_only=True))
    x = torch.as_tensor(stream(f257,'report')[:max(LENGTHS)].astype('i8'),device='cuda')[None]
    assert x.shape==(1,max(LENGTHS))
    if mode=='preflight':
        raw = first.evaluate(model,pools,panel)
        for name,data in raw.items():
            np.testing.assert_array_equal(data,np.load(f423/'fused.npz')[name])
        q,k,v = bench.core.qkv(model.layers[0],model.table(x[:,:64]))
        want = bench.core.dense_attention(q,k,v,model.rot)
        got,_ = kernel.fused(q,k,v,model.rot,pools[0])
        torch.testing.assert_close(want,got,atol=.0001,rtol=0)
        samples = {}
        for n in LENGTHS:
            q,k,v = bench.core.qkv(model.layers[0],model.table(x[:,:n]))
            rot = bench.rotations(n,x.device)
            keys,values,_ = bench.core.build(k,v,pools[0],8,8)
            y,tr = kernel.walk(q,keys,values,rot,True)
            assert torch.isfinite(y).all()
            samples[str(n)] = trace(q,keys,values,rot,tr,y)
            print(n,samples[str(n)])
            del q,k,v,rot,keys,values,y,tr
        write(out/'setup.json',dict(base,trace=samples,observations=observations(SPEC,dict(
            sources=(0,3),anchor=(0,512),long=(0,512),lengths=(0,4),timing=(0,2),rule=(0,5)))))
        return
    setup = load(out/'setup.json')
    assert dict(base,trace=setup['trace'],observations=setup['observations'])==setup
    assert all(row['value']==0 for row in setup['observations'])
    assert mode in ('run','verify')
    raw = {}
    for n in LENGTHS:
        model.rot = bench.rotations(n,x.device)
        inp = x[:,:n]
        ops = dict(Dense=lambda:model.hidden(model.table(inp)), Fused=lambda:kernel.hidden(model,inp,pools))
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
            for op in ops.values():
                y = op()
                assert y.shape==(1,n,256) and torch.isfinite(y).all()
                del y
            torch.cuda.synchronize()
            raw[str(n)] = sweep(ops,mode=='verify')
        print(n,{k:median(r[0] for r in v) for k,v in raw[str(n)].items()})
    write(out/f"timing{int(mode=='verify')}.json",raw)
    if mode=='verify':
        times = [summary(load(out/f'timing{i}.json')) for i in range(2)]
        anchor = {k:sum(x['32768'][k]['ms'] for x in prior['timing'])/2 for k in ('Dense','Fused')}
        verdict,crossing = decision(anchor,times)
        write(out/'scores.json',dict(anchor=anchor,timing=times,setup=digest(out/'setup.json'),
              counts={str(n):bench.counts(n) for n in LENGTHS},decision=verdict,crossover=crossing))
        print(verdict,crossing)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
