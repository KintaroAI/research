"""F446. Matched next-token practice with extra emphasis on one repeated word."""
import gc
import time
import torch
import numpy as np
from torch.nn import functional as F
import recsa_practice as plan
import recsa_continue as base
from recsa_continue import fit,vector,digest

ARMS = ('DenseIntact','DenseResume','LearnedIntact','LearnedResume')


def combine(loss,pos):
    highlighted = torch.gather(loss,0,(pos-1).reshape(1)).squeeze(0)
    return (loss.sum()+128*highlighted)/4224,highlighted


def step(model,pools,opt,row,pos,lr):
    opt.zero_grad(set_to_none=True)
    loss = base.objective(model,pools,row,4096,False)
    objective,word = combine(loss,pos)
    objective.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    opt.param_groups[0]['lr'] = float(lr)
    opt.step()
    return torch.stack([objective.detach(),loss.detach().mean(),word.detach(),norm])


def practice(out,arm,model,pools,batch,targets,schedule,dev):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    frozen = vector(pools) if pools is not None else None
    orig = {k:v.clone() for k,v in model.state_dict().items()}
    trace = [base.validate(model,pools,dev)]
    print(arm,0,'validation',trace[-1],flush=True)
    opt = fit.optimizer(model)
    elapsed = 0.
    start = time.perf_counter()
    history = []
    for i,lr in enumerate(schedule['rate'],1):
        history.append(step(model,pools,opt,batch[i-1],targets[i-1],lr))
        if i%512==0 or i==1:
            stats = torch.stack(history[-512:]).cpu().numpy()
            assert np.isfinite(stats).all()
            print(arm,i,'objective ordinary word norm',stats.mean(0),'elapsed',
                  round(elapsed+time.perf_counter()-start,2),flush=True)
        if i in plan.STEPS:
            torch.cuda.synchronize()
            elapsed += time.perf_counter()-start
            if pools is not None:
                fit.verify_params(model,orig,pools,frozen)
            trace.append(base.validate(model,pools,dev))
            print(arm,i,'validation',trace[-1],flush=True)
            assert np.isfinite(trace).all() and max(trace[-1])<4
            torch.save(model.state_dict(),base.savepoint(out,arm,i))
            start = time.perf_counter()
    model.requires_grad_(False).zero_grad(set_to_none=True)
    np.savez(out/f'{arm}-train.npz',**schedule,steps=torch.stack(history).cpu().numpy(),
             validation=np.array(trace),seconds=elapsed,peak=torch.cuda.max_memory_allocated())


def read(out,arm,model,pools,dev,report,panel,data,verify):
    log = out/(arm+'-train.npz')
    observed = np.load(log)
    if verify:
        for j,i in enumerate(plan.STEPS):
            if i:
                model.load_state_dict(torch.load(base.savepoint(out,arm,i),weights_only=True,map_location='cpu'))
            np.testing.assert_array_equal(base.validate(model,pools,dev),observed['validation'][j])
    raw = base.collect(model,pools,panel,data,report)
    assert all(np.isfinite(v).all() for v in raw.values())
    path = out/(arm+'.npz')
    if verify:
        saved = dict(np.load(path))
        assert set(saved)==set(raw)
        for k in raw:
            np.testing.assert_array_equal(raw[k],saved[k])
    else:
        np.savez(path,**raw)
    return raw,dict(log=digest(log),raw=digest(path),validation=observed['validation'].tolist(),
                    peak=int(observed['peak']),seconds=float(observed['seconds']),
                    states=[digest(base.savepoint(out,arm,i)) for i in plan.STEPS[1:]])
