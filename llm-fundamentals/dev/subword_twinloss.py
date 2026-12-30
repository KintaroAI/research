"""F332. Continue one copying tree under three paired alignment losses."""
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
import breadth_probe as breadth
import fresh_gallery as fg
import align_probe as gate
import align_objectives as task

SPEC=HERE.parent/'tasks/00320-subword-align.json'
MODULES=sorted(set(base.MODULES+['align_objectives','align_probe','subword_twinloss','fresh_gallery',
                                  'subword_countwords','test_subword_twinloss','audit332']))


def paths(root):
    return {i:root/f'exp_{i:05d}'/('001_'+k) for i,k in [
        (257,'corpus'),(313,'filtered'),(314,'dose'),(327,'sibling'),(328,'fresh')]}


def inputs(p):
    source,x,r,val,tst,words,pos=base.inputs(p[257],p[313],p[314])
    cfg=bind(p[257],SPEC,MODULES)
    for i in (327,328):
        s=load(p[i]/'verified.json')
        assert s==load(p[i]/'scores.json') and s['setup']==digest(p[i]/'setup.json')
        c=load(p[i]/'setup.json')
        assert cfg['f257']==c['f257']
        cfg['f'+str(i)]=digest(p[i]/'verified.json')
        if i==327:
            assert c.pop('observations') and c.pop('alignment') and source==c
            for k in ('Start','Copy','Sibling','Shift'):
                assert digest(p[i]/(k+'.npz'))==s['raw'][k]
                if k!='Start':
                    assert s['training'][k]['steps']==8192
                    assert digest(p[i]/(k+'.pt'))==s['training'][k]['weights']
        else:
            assert s['decision']=='success' and digest(p[i]/'panel.npz')==c['panel']
            assert all(not row['hits'] for row in c['history'][-1]['training'].values())
    cfg.update({k:v for k,v in source.items() if k not in cfg})
    old=np.load(p[314]/'Eight.npz')['wire3']
    panels=[dict(np.load(p[i]/'panel.npz')) for i in (313,328)]
    np.testing.assert_array_equal(breadth.edit(panels[0]),words)
    return cfg,x,r,val,tst,old,panels


def earlier(p,k):
    m=net.fresh(p[314])
    if k!='Start':
        m.load_state_dict(torch.load(p[327]/(k+'.pt'),weights_only=True,map_location='cpu'))
    return m


def qualify(p,cfg,rows,val,tst,old,panels):
    gate.controls()
    task.controls()
    for panel in panels:fg.controls(panel)
    for k in ('Start','Copy','Sibling'):
        m=earlier(p,k)
        a=base.measure(m,val,tst,breadth.edit(panels[0]),old)
        with np.load(p[327]/(k+'.npz')) as ref:
            for name,v in a.items():np.testing.assert_array_equal(v,ref[name],strict=True)
        del m
    batch=rows[0]
    for k in task.ARMS:
        m=net.fresh(p[314])
        a=task.Update(m,batch,k)
        assert base.state(m)==cfg['initial']
        assert all(not z.any() for values in a.opt.state.values() for z in values.values())
        v=a(batch,base.gpu(0.)).clone()
        assert torch.isfinite(v).all() and base.state(m)==cfg['initial']
        before=vector(m.teacher)
        v2=a(batch,base.gpu(.0001))
        torch.testing.assert_close(v,v2,atol=.0001,rtol=.0001)
        torch.testing.assert_close(vector(m.teacher),torch.lerp(before,vector(m.tree),net.EMA),
                                   rtol=1e-6,atol=1e-8)
        assert not torch.equal(before,vector(m.tree)) and m.key[1].weight.grad.norm()>0
        assert (m.predictor[0].weight.grad.norm().item()>0)==(k=='Mixed')
        assert all(x.grad is None for x in m.teacher.parameters())
        print(k,v.tolist())
        del m,a
    cfg['observations']=observations(SPEC,{k:(0,v) for k,v in dict(source=5,init=262144,
                       previous=3,updates=3,contrast=64,gallery=1536,decisions=5).items()})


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


@torch.no_grad()
def metrics(m,val,tst,old,panels):
    a=base.measure(m,val,tst,breadth.edit(panels[0]),old)
    root=base.reader.send(m.tree,breadth.edit(panels[1]).reshape(-1,16),16)[0]
    b=m.key(base.gpu(base.values(root))).half().cpu().numpy()
    dest=base.reader.receive(m.tree,root[:768],16,1)[1]
    center=a['keyvalid']
    results={}
    for label,panel,key,read in zip(('f313','f328'),panels,(a['key'],b),(a['open16'],dest),strict=True):
        results[label]=probe.gallery(key,center,panel['ids'],read,panel['pos'])
    sim=fg.cosine(b[:1536].reshape(2,768,-1),center.mean(0,dtype='f8'))
    pool,trace=fg.scores(sim,panels[1])
    np.testing.assert_allclose(pool['intact']['local']['estimate'],results['f328']['intact']['estimate'])
    results['pool']=pool
    for label in ('new','old','donor'):
        ok=a[label]==tst
        results[label]=dict(token=probe.estimate(ok),exact=probe.estimate(ok.all(1)))
    hit=probe.neighbor_hits(a['pred'],a['other'])
    results['forecast']=probe.estimate(hit)
    a.update(key328=b,open328=dest,neighborhood=trace)
    return a,results,(a['new']==tst).all(1).astype('f8')


def main(mode,out,root):
    p=paths(root)
    torch.set_float32_matmul_precision('highest')
    cfg,x,r,val,tst,old,panels=inputs(p)
    out.mkdir(exist_ok=True,parents=True)
    if mode=='preflight':
        qualify(p,cfg,x,val,tst,old,panels)
        return write(out/'setup.json',cfg)
    known=load(out/'setup.json')
    assert known.pop('observations') and known==cfg
    verify=mode=='verify'
    raw,training,views,held={},{},{},{}
    for k in ('Copy','Sibling',*task.ARMS):
        if k in task.ARMS:m,training[k]=train(p,out,k,cfg,x,r,val,verify)
        else:m=earlier(p,k)
        before=base.state(m)
        a,views[k],held[k]=metrics(m,val,tst,old,panels)
        assert before==base.state(m)
        raw[k]=store(out,k,a,verify)[0]
        print(k,[views[k][j]['intact']['estimate'] for j in ('f313','f328')],held[k].mean(),
              views[k]['pool']['intact']['precision'],flush=True)
        del a,m
    res=dict(setup=digest(out/'setup.json'),training=training,raw=raw,views=views,**gate.decisions(views,held))
    if any(v['steps']<8192 for v in training.values()):res.update(decision='negative',stopped=True)
    if verify:assert res==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),res)
    print(res['decision'],res['teacher_gain'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
