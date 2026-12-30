"""F345. Test an explicit choice between equidistant branches."""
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
import twoside_loss as task
import twoside_probe as gate

SPEC=HERE.parent/'tasks/00333-subword-twoside.json'
MODULES=check.MODULES+['twoside_probe','twoside_loss','subword_twoside','test_subword_twoside','audit345']


def inputs(root):
    prior,p,ids,keep,s=check.inputs(root)
    p[344]=root/'exp_00344/001_direction'
    a,x,r,val,test,old,panels=ref.inputs(p)
    np.testing.assert_array_equal(test,ids)
    cfg=bind(p[257],SPEC,MODULES)
    for j,expected in ((332,a),(344,prior)):
        c=load(p[j]/'setup.json')
        assert c.pop('observations') and c==expected
        v=load(p[j]/'verified.json')
        assert v==load(p[j]/'scores.json') and digest(p[j]/'setup.json')==v['setup']
        cfg['f'+str(j)]=digest(p[j]/'verified.json')
        for name,sha in v['raw'].items():assert digest(p[j]/(name+'.npz'))==sha
    assert int(keep.sum())==1348
    coins=task.decisions()
    cfg.update(initial=a['initial'],coins=fingerprint(coins),schedule=a['training'],lr=a['lr'])
    batches=torch.cat([x.reshape(*coins.shape,128),base.gpu(coins[:,:,None])],2)
    assert torch.equal(batches[:,:,:128].reshape_as(x),x)
    return cfg,p,batches,r,val,test,old,panels,keep


def reopen(p,k):
    m=ref.earlier(p,'Sibling' if k=='Sibling' else 'Start')
    if k=='Mixed':
        path=p[332]/'Mixed.pt'
        assert digest(path)==load(p[332]/'verified.json')['training'][k]['weights']
        m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return m


@torch.no_grad()
def measure(m,val,tst,old,panels):
    before=base.state(m)
    a,v,exact=ref.metrics(m,val,tst,old,panels)
    msg=base.reader.send(m.tree,tst.reshape(-1,16),16)[0]
    x=base.gpu(base.values(msg))
    order=torch.arange(len(x),device=x.device)^1
    a['reverse']=m.predict(x[order])[order].cpu().numpy()
    assert base.state(m)==before
    return (a,v,exact,probe.neighbor_hits(a['pred'],a['other']),
            gate.dt.score(a['pred'],a['reverse'],a['other']))


def previous(p,k,val,tst,old,panels,keep):
    result=measure(reopen(p,k),val,tst,old,panels)
    a,v,_,_,d=result
    assert v==load(p[332]/'verified.json')['views'][k]
    with np.load(p[344]/(k+'.npz')) as z:
        np.testing.assert_array_equal(a['reverse'],z['reverse'])
        for name,r in d.items():np.testing.assert_array_equal(r,z[name])
    expected=load(p[344]/'verified.json')['views'][k]
    assert expected=={j:gate.dt.interval(q,keep) for j,q in d.items()}
    return result


def qualify(cfg,p,x,val,tst,old,panels,keep):
    task.controls()
    gate.controls()
    gate.dt.controls()
    for k in ('Mixed','Sibling'):
        previous(p,k,val,tst,old,panels,keep)
    batch=x[0]
    path=p[332]/'Mixed-updates.npy'
    assert digest(path)==load(p[332]/'verified.json')['training']['Mixed']['log']
    refstep=np.load(path)[0]
    for k in task.ARMS:
        m=net.fresh(p[314])
        step=task.Update(m,batch,k)
        assert base.state(m)==cfg['initial']
        assert all(not t.any() for values in step.opt.state.values() for t in values.values())
        v=step(batch,base.gpu(0.)).clone()
        assert base.state(m)==cfg['initial'] and v[10]>0
        np.testing.assert_allclose(v[2:10].cpu().numpy(),refstep[2:],rtol=1e-4,atol=1e-5)
        np.testing.assert_allclose((v[0]-v[10]).item(),refstep[0],rtol=1e-4)
        prior=vector(m.teacher)
        nxt=step(batch,base.gpu(.0001))
        torch.testing.assert_close(v,nxt,rtol=1e-4,atol=1e-5)
        assert all(z.grad is None for z in m.teacher.parameters())
        assert m.direction.grad.norm()>0 and not torch.equal(prior,vector(m.tree))
        torch.testing.assert_close(vector(m.teacher),torch.lerp(prior,vector(m.tree),net.EMA),
                                    rtol=1e-6,atol=1e-8)
        print(k,'extra',v[10].item())
        del step,m
    cfg['observations']=observations(SPEC,{k:(0,v) for k,v in dict(source=7,passages=1348,
                     teacher=2,coin=262144,updates=2,scenarios=4).items()})


def train(p,out,k,cfg,x,r,val,verify):
    m=net.fresh(p[314])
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
    for k in ('Mixed','Sibling',*task.ARMS):
        if k in task.ARMS:
            m,training[k]=train(p,out,k,cfg,x,r,val,verify)
            row=measure(m,val,tst,old,panels)
            del m
        else:row=previous(p,k,val,tst,old,panels,keep)
        a,views[k],exact[k],hits[k],scores[k]=row
        raw[k]=store(out,k,dict(**a,keep=keep),verify)[0]
        print(k,scores[k]['balanced'][keep].mean(),exact[k].mean(),hits[k].mean(),flush=True)
        del a,row
    s=dict(setup=digest(setup),raw=raw,training=training,views=views,
           **gate.judge(views,keep,scores,hits,exact))
    if any(v['steps']<8192 for v in training.values()):s.update(decision='negative',stopped=True)
    if verify:assert s==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),s)
    print(s['decision'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
