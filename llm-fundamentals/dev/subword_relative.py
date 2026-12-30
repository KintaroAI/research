"""F354. Separate directional preference from the attraction to both branches."""
from pathlib import Path
import sys
import time
import torch
import numpy as np

from subword_common import HERE,bind,digest,load,write,observations,fingerprint,vector
import subword_twinloss as ref
import subword_direction as check
import subword_sibling as base
import sibling_tree as net
import sibling_probe as probe
from subword_countwords import store
import subword_twoside as prev
import relative_heads as task
import relative_probe as gate

SPEC=HERE.parent/'tasks/00342-subword-relative.json'
MODULES=prev.MODULES+['relative_probe','relative_heads','subword_relative','test_subword_relative','audit354']



def inputs(root):
    config,p,x,r,val,tst,old,panels,keep=prev.inputs(root)
    p[345]=q=root/'exp_00345/001_twoside'
    saved=load(q/'setup.json')
    assert saved.pop('observations') and config==saved
    info=load(q/'verified.json')
    assert info==load(q/'scores.json') and info['setup']==digest(q/'setup.json')
    for name,sha in info['raw'].items():assert digest(q/(name+'.npz'))==sha
    cfg=bind(p[257],SPEC,MODULES)
    initial=task.fresh(p[314])
    cfg.update(initial=base.state(initial),extra=sum(a.numel() for a in initial.previous.parameters()),
        coins=config['coins'],schedule=config['schedule'],lr=config['lr'],f345=digest(q/'verified.json'))
    return cfg,p,x,r,val,tst,old,panels,keep


def previous(p,k,val,tst,old,panels,keep):
    q=p[345]
    info=load(q/'verified.json')
    if k in prev.task.ARMS:
        m,_=prev.train(p,q,k,load(q/'setup.json'),None,None,val,True)
        row=prev.measure(m,val,tst,old,panels)
    else:row=prev.previous(p,k,val,tst,old,panels,keep)
    a,v,_,_,d=row
    assert v==info['views'][k]
    with np.load(q/(k+'.npz')) as z:
        for name,arr in a.items():np.testing.assert_array_equal(z[name],arr)
    assert info['directions'][k]=={j:gate.interval(t,keep) for j,t in d.items()}
    return row


def qualify(cfg,p,x,val,tst,old,panels,keep):
    task.controls()
    gate.controls()
    gate.prior.controls()
    for k in ('Mixed','Sibling','Coin','Ordered'):
        previous(p,k,val,tst,old,panels,keep)
    batch=x[0]
    for k,refname in zip(task.ARMS,prev.task.ARMS,strict=True):
        path=p[345]/(refname+'-updates.npy')
        assert digest(path)==load(p[345]/'verified.json')['training'][refname]['log']
        refstep=np.load(path)[0]
        m=task.fresh(p[314])
        assert all(torch.equal(a,b) and a.data_ptr()!=b.data_ptr() for a,b in
                   zip(m.predictor.parameters(),m.previous.parameters(),strict=True))
        initial=net.fresh(p[314])
        assert all(torch.equal(m.state_dict()[j],a) for j,a in initial.state_dict().items())
        step=task.Update(m,batch,k)
        assert base.state(m)==cfg['initial']
        assert all(not t.any() for values in step.opt.state.values() for t in values.values())
        v=step(batch,base.gpu(0.)).clone()
        assert base.state(m)==cfg['initial'] and v[10]>0
        # Entry 1 is the unclipped gradient norm. Splitting a parameter changes it.
        assert torch.isfinite(v[1]) and v[1]>0
        losses=np.arange(len(refstep))!=1
        np.testing.assert_allclose(v.cpu().numpy()[losses],refstep[losses],rtol=1e-4,atol=1e-5)
        prior=vector(m.teacher)
        nxt=step(batch,base.gpu(.0001))
        torch.testing.assert_close(v,nxt,rtol=1e-4,atol=1e-5)
        assert all(z.grad is None for z in m.teacher.parameters())
        assert m.direction.grad.norm()>0 and not torch.equal(prior,vector(m.tree))
        torch.testing.assert_close(vector(m.teacher),torch.lerp(prior,vector(m.tree),net.EMA),
                                    rtol=1e-6,atol=1e-8)
        assert not torch.equal(vector(m.previous),vector(m.predictor))
        print(k,'extra',v[10].item())
        del step,m
    cfg['observations']=observations(SPEC,{k:(0,v) for k,v in dict(source=2,passages=1348,
                     teacher=2,branches=2,choices=4,scenarios=4).items()})


def train(p,out,k,cfg,x,r,val,verify):
    m=task.fresh(p[314])
    assert base.state(m)==cfg['initial']
    path,log=out/(k+'.pt'),out/(k+'-updates.npy')
    if verify:
        info=load(out/'scores.json')['training'][k]
        assert digest(path)==info['weights'] and digest(log)==info['log']
        m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        assert base.validation(m,val)==info['checks'][str(info['steps'])]
        return m,info
    a=task.Update(m,x[0],k)
    assert base.state(m)==cfg['initial']
    torch.cuda.synchronize()
    start=time.monotonic()
    updates=torch.empty((len(x),11),device='cuda')
    checks={}
    for i in range(len(x)+1):
        if i:updates[i-1].copy_(a(x[i-1],r[i-1]))
        if i in net.CHECKS:
            assert torch.isfinite(updates[:i]).all()
            checks[str(i)]=base.validation(m,val)
            print(k,i,checks[str(i)],round(time.monotonic()-start,2),flush=True)
            if i==4096 and max(checks[j]['token'] for j in ('2048','4096'))<.9:break
    info=dict(seconds=time.monotonic()-start,steps=i,checks=checks)
    torch.save(m.state_dict(),path)
    np.save(log,updates[:i].cpu().numpy())
    info.update(weights=digest(path),log=digest(log))
    return m,info


def main(mode,out,root):
    torch.set_float32_matmul_precision('highest')
    out.mkdir(exist_ok=True,parents=True)
    cfg,p,x,r,val,tst,old,panels,keep=inputs(root)
    setup=out/'setup.json'
    if mode=='preflight':
        qualify(cfg,p,x,val,tst,old,panels,keep)
        return write(setup,cfg)
    prior=load(setup)
    assert prior.pop('observations') and prior==cfg
    verify=mode=='verify'
    training,views,exact,hits,scores,raw={},{},{},{},{},{}
    for k in ('Mixed','Sibling','Coin','Ordered',*task.ARMS):
        if k in task.ARMS:
            m,training[k]=train(p,out,k,cfg,x,r,val,verify)
            row=prev.measure(m,val,tst,old,panels)
            del m
        else:row=previous(p,k,val,tst,old,panels,keep)
        a,views[k],exact[k],hits[k],scores[k]=row
        scores[k].update(gate.assign(*gate.margins(a['pred'],a['reverse'],a['other']),keep))
        raw[k]=store(out,k,dict(**a,keep=keep),verify)[0]
        print(k,scores[k]['relative'][keep].mean(),scores[k]['balanced'][keep].mean(),exact[k].mean(),hits[k].mean(),flush=True)
        del a,row
    s=dict(setup=digest(setup),raw=raw,training=training,views=views,
           **gate.judge(views,keep,scores,hits,exact))
    if any(v['steps']<8192 for v in training.values()):
        s.update(stopped=True)
        s['tests']['Split']['decision']=s['independent']['decision']='negative'
    if verify:assert s==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),s)
    print(s['decision'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
