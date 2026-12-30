"""F340. Continue one shared tree with two independently updated heads."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

from subword_common import HERE,bind,load,digest,write,observations,vector
from subword_countwords import store
import subword_sibling as base
import sibling_tree as net
import sibling_probe as probe
import fresh_gallery as fg
import subword_twinloss as ref
import fork_probe as gate
import fork_heads as task

SPEC=HERE.parent/'tasks/00328-subword-fork.json'
MODULES=ref.MODULES+['fork_probe','fork_heads','subword_fork','test_subword_fork','audit340']
CONTROLS=('Copy','Sibling','Unpaired','Paired','Mixed')


def inputs(p):
    origin,x,r,val,tst,old,panels=ref.inputs(p)
    cfg=bind(p[257],SPEC,MODULES)
    prior=load(p[332]/'verified.json')
    assert prior==load(p[332]/'scores.json') and digest(p[332]/'setup.json')==prior['setup']
    c=load(p[332]/'setup.json')
    assert c.pop('observations') and c==origin
    for k in CONTROLS:
        assert digest(p[332]/(k+'.npz'))==prior['raw'][k]
        if k in prior['training']:
            rec=prior['training'][k]
            assert digest(p[332]/(k+'.pt'))==rec['weights'] and rec['steps']==8192
            assert digest(p[332]/(k+'-updates.npy'))==rec['log']
    m=task.fresh(p[314])
    cfg.update(f332=digest(p[332]/'verified.json'),initial=base.state(m),
               added=vector(m.second).numel(),total=vector(m).numel())
    assert cfg['total']==origin['parameters']['total']+cfg['added']
    return cfg,x,r,val,tst,old,panels


def reopen(p,k):
    m=ref.earlier(p,'Start')
    m.load_state_dict(torch.load(p[327 if k in ('Copy','Sibling') else 332]/(k+'.pt'),
                                 weights_only=True,map_location='cpu'))
    return m


def qualify(p,cfg,x,val,tst,old,panels):
    gate.controls()
    task.controls()
    task.aligned.controls()
    for panel in panels:fg.controls(panel)
    for k in ('Paired','Mixed'):
        a,v,_=ref.metrics(reopen(p,k),val,tst,old,panels)
        assert v==load(p[332]/'verified.json')['views'][k]
        with np.load(p[332]/(k+'.npz')) as z:
            for name in z.files:np.testing.assert_array_equal(a[name],z[name],strict=True)
    batch=x[0]
    expected=np.load(p[332]/'Mixed-updates.npy')[0]
    initial=net.fresh(p[314])
    for k in task.ARMS:
        m=task.fresh(p[314])
        for name,param in initial.state_dict().items():assert torch.equal(param,m.state_dict()[name])
        assert torch.equal(vector(m.key),vector(m.second))
        a=task.Update(m,batch,k)
        assert base.state(m)==cfg['initial']
        assert all(not z.any() for values in a.opt.state.values() for z in values.values())
        v=a(batch,base.gpu(0.)).clone()
        assert torch.isfinite(v).all() and base.state(m)==cfg['initial']
        mask=np.arange(len(v))!=1  # global gradient norm changes after the split
        np.testing.assert_allclose(v.cpu().numpy()[mask],expected[mask],rtol=1e-4,atol=1e-5)
        before=vector(m.teacher)
        v2=a(batch,base.gpu(.0001))
        torch.testing.assert_close(v,v2,atol=.0001,rtol=.0001)
        torch.testing.assert_close(vector(m.teacher),torch.lerp(before,vector(m.tree),net.EMA),
                                   rtol=1e-6,atol=1e-8)
        assert not torch.equal(before,vector(m.tree)) and not torch.equal(vector(m.key),vector(m.second))
        assert all(t.weight.grad.norm().item()>0 for t in (m.key[1],m.second[1],m.predictor[0]))
        assert all(z.grad is None for z in m.teacher.parameters())
        print(k,v.tolist())
        del m,a
    cfg['observations']=observations(SPEC,{k:(0,v) for k,v in dict(source=6,init=262144,
                       previous=2,updates=2,contrast=64,gallery=1536,decisions=9).items()})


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
    updates=torch.empty((len(x),10),device='cuda')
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
    p={**ref.paths(root),332:root/'exp_00332'/'001_align'}
    torch.set_float32_matmul_precision('highest')
    cfg,x,r,val,tst,old,panels=inputs(p)
    out.mkdir(exist_ok=True,parents=True)
    if mode=='preflight':
        qualify(p,cfg,x,val,tst,old,panels)
        return write(out/'setup.json',cfg)
    known=load(out/'setup.json')
    assert known.pop('observations') and known==cfg
    verify=mode=='verify'
    raw,training,views,held,hits={},{},{},{},{}
    for k in (*CONTROLS,*task.ARMS):
        if k in task.ARMS:m,training[k]=train(p,out,k,cfg,x,r,val,verify)
        else:m=reopen(p,k)
        before=base.state(m)
        a,views[k],held[k]=ref.metrics(m,val,tst,old,panels)
        assert before==base.state(m)
        if k in CONTROLS:assert views[k]==load(p[332]/'verified.json')['views'][k]
        hits[k]=probe.neighbor_hits(a['pred'],a['other'])
        raw[k]=store(out,k,a,verify)[0]
        print(k,[views[k][j]['intact']['estimate'] for j in ('f313','f328')],held[k].mean(),
              hits[k].mean(),flush=True)
        del a,m
    res=dict(setup=digest(out/'setup.json'),training=training,raw=raw,views=views,
             **gate.decisions(views,held,hits))
    if any(v['steps']<8192 for v in training.values()):res.update(decision='negative',stopped=True)
    if verify:assert res==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),res)
    print(res['decision'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
