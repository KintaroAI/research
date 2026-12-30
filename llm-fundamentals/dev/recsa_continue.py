"""F435. Matched schedules and scoring for 4,096 targets with and without resets."""
import gc
import time
import numpy as np
import torch
from torch.nn import functional as F

import recsa_backward as fast
import recsa_interrupt as prompt
from subword_common import digest,stream,vector

fit = fast.fit
STEPS = (0,512,2048,8192,16384)
ARMS = ('DenseShort','DenseLong','LearnedShort','LearnedLong')
LENGTHS = (1024,4096)


def batches(f257):
    raw = stream(f257,'train')
    count = STEPS[-1]
    idx = np.random.default_rng(4351).permutation((len(raw)-1)//4096)[:count]
    assert idx.shape==(count,) and len(np.unique(idx))==count
    batch = torch.as_tensor(raw[idx[:,None]*4096+np.arange(4097)].astype('i8'),device='cuda')
    i = np.arange(1,count+1)
    rate = .00005*np.minimum(1,i/256)*np.minimum(1,.01+.99*(count-i)/3072)
    return idx,batch,rate


def evalrows(f257):
    def rows(split,count):
        raw = stream(f257,split)[:count*4096+1]
        assert len(raw)==count*4096+1
        return torch.as_tensor(raw.astype('i8'),device='cuda').unfold(0,4097,4096)
    return rows('validation',4),rows('report',16)


def inputs(row,n):
    return row[:-1].view(-1,n),row[1:].view(-1,n)


def forward(model,pools,ids):
    if pools is None:
        return model(ids)
    if torch.is_grad_enabled():
        return fast.predict(model,ids,pools)
    return model.read(prompt.kernel.hidden(model,ids,pools))


def objective(model,pools,row,n,reduce=True):
    x,y = inputs(row,n)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        z = forward(model,pools,x)
        return F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='mean' if reduce else 'none')


@torch.no_grad()
def costs(model,pools,rows):
    model.rot = prompt.bench.rotations(4096,'cuda')
    return {str(n):torch.stack([objective(model,pools,r,n,False) for r in rows])
            .double().cpu().numpy().reshape(-1,n)/np.log(2) for n in LENGTHS}


def validate(model,pools,rows):
    return [float(a.mean()) for a in costs(model,pools,rows).values()]


def step(model,opt,pools,row,n,lr):
    opt.zero_grad(set_to_none=True)
    value = objective(model,pools,row,n)
    value.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    opt.param_groups[0]['lr'] = float(lr)
    opt.step()
    return torch.stack([value.detach(),norm])


def savepoint(out,arm,i):
    return out/f'{arm}-{i}.pt'


def train(out,arm,model,pools,batch,idx,rate,validation):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    fixed = vector(pools) if pools is not None else None
    original = {k:v.clone() for k,v in model.state_dict().items()}
    curve = [validate(model,pools,validation)]
    print(arm,0,'validation',curve[-1],flush=True)
    opt = fit.optimizer(model)
    n = 4096 if arm.endswith('Long') else 1024
    elapsed = 0.
    start = time.perf_counter()
    history = []
    for i,lr in enumerate(rate,1):
        history.append(step(model,opt,pools,batch[i-1],n,lr))
        if i%128==0 or i==1:
            stats = torch.stack(history[-128:]).cpu().numpy()
            assert np.isfinite(stats).all()
            print(arm,i,'nats, norm',stats.mean(0),'elapsed',
                  round(elapsed+time.perf_counter()-start,2),flush=True)
        if i in STEPS:
            torch.cuda.synchronize()
            elapsed += time.perf_counter()-start
            if pools is not None:
                fit.verify_params(model,original,pools,fixed)
            curve.append(validate(model,pools,validation))
            print(arm,i,'validation',curve[-1],flush=True)
            assert curve[-1][0]<4 and curve[-1][1]<6
            torch.save(model.state_dict(),savepoint(out,arm,i))
            start = time.perf_counter()
    model.requires_grad_(False).zero_grad(set_to_none=True)
    np.savez(out/f'{arm}-train.npz',indices=idx,rate=rate,steps=torch.stack(history).cpu().numpy(),
             validation=np.array(curve),seconds=elapsed,peak=torch.cuda.max_memory_allocated())


def case(data,label):
    n = 1024 if label=='Base' else int(label.lstrip('LeadGp'))
    return prompt.extend(data,n,label.startswith('Gap'))


def probe(model,pools,data,label):
    x,q,cue = case(data,label)
    return prompt.evaluate(model,x,q,cue,data['tgt'],pools)


def collect(model,pools,panel,data,report):
    records = {'all':fast.base.baseline(panel,model,pools)}
    for name in ['Base','Lead4096','Gap4096','Lead16384','Gap16384']:
        records[name] = probe(model,pools,data,name)
    names = {f'{key}_{name}':a for key,r in records.items() for name,a in r.items()}
    return dict(names,**costs(model,pools,report))


def score(out,arm,model,pools,validation,report,panel,data,verify):
    log = out/(arm+'-train.npz')
    observed = np.load(log)
    if verify:
        for j,i in enumerate(STEPS):
            if i:
                model.load_state_dict(torch.load(savepoint(out,arm,i),weights_only=True,map_location='cpu'))
            result = validate(model,pools,validation)
            np.testing.assert_array_equal(result,observed['validation'][j])
    raw = collect(model,pools,panel,data,report)
    assert all(np.isfinite(v).all() for v in raw.values())
    path = out/(arm+'.npz')
    if verify:
        saved = dict(np.load(path))
        assert set(saved)==set(raw)
        for k,v in raw.items():
            np.testing.assert_array_equal(v,saved[k])
    else:
        np.savez(path,**raw)
    return raw,dict(log=digest(log),raw=digest(path),validation=observed['validation'].tolist(),
                    peak=int(observed['peak']),seconds=float(observed['seconds']),
                    states=[digest(savepoint(out,arm,i)) for i in STEPS[1:]])
