"""F320. Keep leaf messages readable while training a recursive copy task."""
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend,sdpa_kernel

import subword_dose as dose
import subword_prevention as fit
import subword_recursion as rec
from subword_common import HERE,Step,bind,digest,fingerprint,load,observations,vector,write
from subword_integrity import store

SPEC = HERE.parent/'tasks/00308-subword-tworeaders.json'
MODULES = [*dose.MODULES,'audit320','subword_tworeaders','test_subword_tworeaders']
ARM = 'Dual'


def screens(old,fresh,tokens,passages,control_tokens,control_exact,original):
    return dict(legacy=100*old>=95*7808,fresh=100*fresh>=99*5239,
                tokens=100*(control_tokens-tokens)<=131072,
                exact=100*(control_exact-passages)<=5*2048,original=original)


def decision(result,control):
    arm = result['arms'][ARM]
    seq = arm['tokens']['64']
    ref = control['arms']['Eight']['tokens']['64']
    return screens(arm['legacy']['all']['correct'],arm['markers']['primary']['natural'][0]['correct'],
                   seq['all']['correct'],seq['spans']['correct'],ref['all']['correct'],
                   ref['spans']['correct'],result['judgments'][ARM]['decision']=='success')


def controls():
    args = [7418,5187,129762,1946,131072,2048,True]
    assert all(screens(*args).values())
    for i in (0,1,2,3,6):
        values = args.copy()
        values[i] -= 1
        assert sum(screens(*values).values())==4


def snapshot(model):
    assert not model.training
    assert not any(p.requires_grad or p.grad is not None for p in model.parameters())
    state = [*model.parameters(),*model.buffers()]
    return fingerprint(torch.cat([p.flatten() for p in state]).cpu().numpy())


def read_old(model,packets,ids):
    logits = model.read(packets)
    return F.cross_entropy(logits.float().flatten(0,1),ids.flatten())


def augmented(teacher):
    def objective(model,ids):
        base,*terms = model.objective(ids)
        with torch.no_grad():
            stored = teacher.encode(ids.reshape(-1,8))
        term = read_old(model,stored,ids)
        return base+.25*term,*terms,term
    return objective


def start(model,teacher,x):
    initial = vector(model)
    assert all(p.grad is None for p in model.parameters())
    step = Step(model,x,augmented(teacher))
    assert torch.equal(initial,vector(model))
    assert step.opt.state and all(not v.any() for s in step.opt.state.values() for v in s.values())
    return step


def update_checks(f259,f263,teacher,rows,seq,draws,val):
    batches = []
    for i in (0,1):
        a,b,c = [torch.as_tensor(z[i],device='cuda') for z in (seq,draws['pos'],draws['ids'])]
        batches.append(fit.batch(rows,a,'Uniform',b,c))
    x = batches[0]
    model = rec.fresh('Mean',f259)
    assert rec.evaluate(model,val)==load(f263/'verified.json')['updates']['Mean']['history']['0']
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        stored = teacher.encode(x.reshape(-1,8))
        assert not stored.requires_grad and torch.equal(stored,stored.half().float())
        assert torch.equal(stored,model.encode(x.reshape(-1,8)))
        extra = read_old(model,stored,x)
        assert read_old(model,stored.roll(128,0),x)>extra
        ordinary = model.objective(x)
        full = augmented(teacher)(model,x)
        torch.testing.assert_close(full[0],ordinary[0]+extra/4)
        torch.testing.assert_close(full[-1],extra)
        torch.testing.assert_close(ordinary[1],extra,atol=1e-5,rtol=1e-4)
    extra.backward()
    assert model.positions.grad.norm()>0 and model.base.table.weight.grad.norm()>0
    assert model.levels.grad is None and model.queries.grad is None
    model = rec.fresh('Mean',f259)
    initial = vector(model)
    step = start(model,teacher,x)
    for ex,rate in zip(batches,[0.,.00001],strict=True):
        observed = step(ex,torch.tensor(rate,device='cuda'))
        assert torch.isfinite(observed).all() and observed[1]>0
        assert torch.equal(initial,vector(model))==(rate==0)
        if rate==0:
            np.testing.assert_allclose(observed[0].item(),full[0].item(),atol=1e-6,rtol=1e-6)
            np.testing.assert_allclose(observed[-1].item(),extra.item(),atol=1e-6,rtol=1e-6)
    return dict(initial=fingerprint(initial.cpu().numpy()),loss=full[0].item(),ordinary=ordinary[0].item(),
                extra=extra.item())


def train(out,f259,teacher,rows,val,seq,rates,draws,expected):
    model = rec.fresh('Mean',f259)
    assert fingerprint(vector(model).cpu().numpy())==expected['initial']
    ix,lr,pos,ids = [torch.as_tensor(a,device='cuda') for a in (seq,rates,draws['pos'],draws['ids'])]

    def get(i):
        return fit.batch(rows,ix[i],'Uniform',pos[i],ids[i])

    step = start(model,teacher,get(0))
    log = torch.empty(len(rates),8,device='cuda')
    history = {}
    torch.cuda.synchronize()
    begin = time.monotonic()
    for i in range(len(rates)+1):
        if i:
            log[i-1].copy_(step(get(i-1),lr[i-1]))
        if i==1:
            np.testing.assert_allclose(log[0,[0,7]].cpu().numpy(),
                                       [expected['loss'],expected['extra']],rtol=1e-6,atol=1e-6)
        if i and i%100==0:
            assert torch.isfinite(log[i-100:i]).all()
            if i==100 or i%1000==0:
                print(ARM,i,log[i-100:i,[0,7]].mean(0).tolist(),time.monotonic()-begin)
        if i in fit.test.CHECKPOINTS:
            score = history[str(i)] = rec.evaluate(model,val)
            print(ARM,i,'validation',[round(x['acc'],5) for x in score])
            if i==10000 and rec.should_stop(history):
                break
    elapsed = time.monotonic()-begin
    trace = out/(ARM+'-updates.npz')
    log = log[:i].cpu().numpy()
    with trace.open('xb') as f:
        np.savez(f,starts=seq[:i],rates=rates[:i],log=log)
    ckpt = out/(ARM+'.pt')
    with ckpt.open('xb') as f:
        torch.save(model.state_dict(),f)
    return dict(steps=i,seconds=elapsed,history=history,log=digest(trace),weights=digest(ckpt),
                initial_loss=float(log[0,0]),last100=log[-100:].astype(float).mean(0).tolist())


def main(mode,out,f257,f259,f263,f292,f296,f314):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    cfg,source,starts,rates,draws,p,placements,prior = dose.inputs(f257,f259,f263,f292,f296)
    val = rec.panel(f257,'validation')
    teacher = fit.load_model(f259/'Mean.pt',True)
    legacy = fit.old_packets(teacher,p)
    cfg['legacy'] = fingerprint(legacy)
    ref = load(f314/'setup.json')
    control = load(f314/'verified.json')
    assert control==load(f314/'scores.json') and control['setup']==digest(f314/'setup.json')
    assert cfg=={k:v for k,v in ref.items() if k in cfg}
    assert control['updates']['Eight']['steps']==30000
    for k,suff in [('weights','.pt'),('log','-updates.npz'),('raw','.npz')]:
        assert digest(f314/('Eight'+suff))==control['updates']['Eight'][k]
    cfg.update(bind(f257,SPEC,MODULES))
    cfg.update(f314=digest(f314/'verified.json'),teacher=snapshot(teacher))
    seq = np.arange(starts.size).reshape(starts.shape)
    rows,old,gpu = dose.staged(source,starts,placements,8)
    assert fingerprint(rows)==ref['prepared']['Eight']
    cfg['prepared'] = {ARM:fingerprint(rows)}
    if mode=='preflight':
        out.mkdir(parents=True,exist_ok=True)
        dose.controls()
        controls()
        rec.oracle()
        fit.reading.controls(p)
        assert rec.check_wire(rec.fresh('Mean',f259),val,f259)>.98
        baseline = fit.load_model(f314/'Eight.pt')
        bank,streams = fit.score(baseline,p,'Eight',legacy)
        assert streams==control['streams']['Eight']
        assert store(f314,'Eight-markers',bank,True)==control['markers']['Eight']
        for i in range(2):
            expected = source[starts[i,:,None]+np.arange(64)]
            expected[np.arange(32)[:,None],placements['pos'][seq[i]]] = placements['ids'][seq[i]]
            ix,pos,ids = [torch.as_tensor(x[i],device='cuda') for x in (seq,draws['pos'],draws['ids'])]
            np.testing.assert_array_equal(expected,fit.batch(gpu,ix,'Uniform',pos,ids).cpu().numpy())
        checks = update_checks(f259,f263,teacher,gpu,seq,draws,val)
        assert checks['initial']==ref['updates']['Eight']['initial']
        np.testing.assert_allclose(checks['ordinary'],ref['updates']['Eight']['loss'],rtol=1e-6,atol=1e-6)
        cfg['updates'] = {ARM:checks}
        assert cfg['teacher']==snapshot(teacher)
        n = dict(prior=6,order=len(seq),placements=seq.size,updates=2,legacy=7808,baseline=5239,
                 teacher=2,wire=4,criteria=5)
        cfg['observations'] = observations(SPEC,{k:(0,v) for k,v in n.items()})
        return write(out/'setup.json',cfg)

    pre = load(out/'setup.json')
    assert cfg=={k:v for k,v in pre.items() if k not in ('updates','observations')}
    replay = mode=='verify'
    result = dict(setup=digest(out/'setup.json'),updates={},arms={},streams={},markers={},
                  judgments={},damage={},files={},exposure={})
    if replay:
        info = load(out/'scores.json')['updates'][ARM]
        assert digest(out/(ARM+'-updates.npz'))==info['log']
        assert digest(out/(ARM+'.pt'))==info['weights']
    else:
        info = train(out,f259,teacher,gpu,val,seq,rates,draws,pre['updates'][ARM])
    result['updates'][ARM] = info
    assert cfg['teacher']==snapshot(teacher)
    assert fingerprint(gpu.cpu().numpy().astype('<u2'))==pre['prepared'][ARM]
    counts = dose.exposure(rows,old,placements,info['steps'],8)
    result['exposure'][ARM] = fit.test.summary_exposure(counts,p,True)
    result['files'][ARM] = store(out,ARM+'-exposure',counts,replay)
    errors = {ARM:dose.score(out,ARM,f257,f259,f263,f296,p,legacy,prior,result,replay)}
    result['retention'] = decision(result,control)
    result['decision'] = 'success' if all(result['retention'].values()) else 'negative'
    print(result['decision'],result['retention'])
    if replay:
        assert result==load(out/'scores.json')
        write(out/'agreement.json',errors)
        write(out/'verified.json',result)
    else:
        write(out/'scores.json',result)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==9
    main(sys.argv[1],*map(Path,sys.argv[2:]))
