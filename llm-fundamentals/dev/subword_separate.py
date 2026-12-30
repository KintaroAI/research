"""F362. Match two training orders and three ways of using a shared representation."""
from pathlib import Path
import sys
import time
import torch
import numpy as np

from subword_common import HERE,bind,digest,load,write,observations,fingerprint,vector,stream
import subword_sibling as base
import sibling_tree as net
import subword_relative as prev
from subword_countwords import store
import separate_heads as task
import separate_probe as gate

SPEC=HERE.parent/'tasks/00350-subword-separate.json'
MODULES=prev.MODULES+['subword_separate','test_subword_separate','separate_heads','separate_probe','audit362']


def inputs(root):
    old,p,x,r,*tests=prev.inputs(root)
    q=p[354]=root/'exp_00354/001_relative'
    cfg=bind(p[257],SPEC,MODULES)
    baseline=load(q/'setup.json')
    assert baseline.pop('observations') and old==baseline
    s=load(q/'verified.json')
    assert s==load(q/'scores.json') and digest(q/'setup.json')==s['setup']
    assert s['independent']['decision']=='success'
    assert digest(q/'Split.npz')==s['raw']['Split']
    cfg['f354']=digest(q/'verified.json')
    cfg['lr']=old['lr']
    cfg['schedule']=old['schedule']
    rows=task.schedule(stream(p[257],'train'))
    assert not np.array_equal(x[:,:,:128].cpu().numpy(),rows)
    cfg['repeat']=fingerprint(rows)
    cfg['initial']={str(i)+k:base.state(task.fresh(p[314],k,i)) for i in range(2) for k in task.ARMS}
    assert cfg['initial']['0Split']==old['initial']
    return cfg,p,[x[:,:,:128],base.gpu(rows.astype('i8'))],r,*tests


def evaluate(m,val,tst,old,panels,keep):
    a,v,_,_,d=prev.prev.measure(m,val,tst,old,panels)
    d.update(prev.gate.assign(*prev.gate.margins(a['pred'],a['reverse'],a['other']),keep))
    return a,v,d


def original(p,val,tst,old,panels,keep):
    m,_=prev.train(p,p[354],'Split',load(p[354]/'setup.json'),None,None,val,True)
    a,v,d=evaluate(m,val,tst,old,panels,keep)
    expected=load(p[354]/'verified.json')
    assert expected['views']['Split']==v
    with np.load(p[354]/'Split.npz') as src:
        for name,y in a.items():np.testing.assert_array_equal(y,src[name])
    assert expected['assignment']['Split']['scores']=={j:gate.interval(t,keep) for j,t in d.items()}
    return a,v,d


def qualify(cfg,p,streams,*panels):
    task.controls()
    gate.controls()
    original(p,*panels)
    path=p[354]/'Split-updates.npy'
    assert digest(path)==load(p[354]/'verified.json')['training']['Split']['log']
    for i,x in enumerate(streams):
        first=None
        for k in task.ARMS:
            m=task.fresh(p[314],k,i)
            a=task.Update(m,x[0])
            assert base.state(m)==cfg['initial'][str(i)+k]
            y=a(x[0],base.gpu(.0)).clone()
            assert base.state(m)==cfg['initial'][str(i)+k]
            losses=(torch.arange(11,device=y.device)!=1)
            if first is None:
                first=y[losses]
                if not i:np.testing.assert_allclose(y.cpu().numpy(),np.load(path)[0],rtol=1e-4,atol=1e-5)
            torch.testing.assert_close(y[losses],first,rtol=1e-4,atol=1e-5)
            prior=vector(m.teacher)
            a(x[0],base.gpu(.0001))
            assert all(v.grad is None for v in m.teacher.parameters())
            assert m.direction.grad.norm()>0 and not torch.equal(prior,vector(m.tree))
            torch.testing.assert_close(vector(m.teacher),torch.lerp(prior,vector(m.tree),net.EMA),
                                        rtol=1e-6,atol=1e-8)
            print(i,k,'starts equal',float(y[0]),'gradient norm',float(y[1]),flush=True)
            del m,a
    cfg['observations']=observations(SPEC,{k:(0,v) for k,v in dict(baseline=1348,
                     schedule=2,gradients=3,updates=6,cases=8,pairings=2).items()})


def train(p,out,arm,i,cfg,x,r,val,verify):
    k=str(i)+arm
    m=task.fresh(p[314],arm,i)
    assert base.state(m)==cfg['initial'][k]
    path,log=out/(k+'.pt'),out/(k+'-updates.npy')
    if verify:
        info=load(out/'scores.json')['training'][k]
        assert digest(path)==info['weights'] and digest(log)==info['log']
        m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        assert base.validation(m,val)==info['checks'][str(info['steps'])]
        return m,info
    a=task.Update(m,x[0])
    assert base.state(m)==cfg['initial'][k]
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
    cfg,p,streams,r,*tests=inputs(root)
    setup=out/'setup.json'
    if mode=='preflight':
        qualify(cfg,p,streams,*tests)
        return write(setup,cfg)
    prior=load(setup)
    assert prior.pop('observations') and prior==cfg
    verify=mode=='verify'
    val,*_,keep=tests
    training,results,raw={},{},{}
    for i,x in enumerate(streams):
        views,directions={},{}
        for k in task.ARMS:
            name=str(i)+k
            if name=='0Split':a,v,d=original(p,*tests)
            else:
                m,training[name]=train(p,out,k,i,cfg,x,r,val,verify)
                a,v,d=evaluate(m,*tests)
                del m
            views[k],directions[k]=v,d
            raw[name]=store(out,name,dict(**a,keep=keep),verify)[0]
            print(name,*(v[j]['intact']['estimate'] for j in ('f313','f328')),
                  d['balanced'][keep].mean(),d['relative'][keep].mean(),flush=True)
        results[str(i)]=dict(views=views,**gate.compare(views,keep,directions))
    stopped=any(t['steps']<8192 for t in training.values())
    def verdict(k):
        rules=[v['tests'][k]['decision'] for v in results.values()]
        return 'negative' if stopped else gate.overall(rules)
    s=dict(setup=digest(setup),raw=raw,results=results,training=training,
           stopped=stopped,decision=verdict('Isolated'),private=verdict('Private'))
    if verify:assert s==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),s)
    print(s['decision'],s['private'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
