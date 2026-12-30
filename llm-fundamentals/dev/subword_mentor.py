"""F337. Keep reconstruction, teacher projection size and schedules fixed."""
from pathlib import Path
import sys
import time
import numpy as np
import torch

import align_probe as gate
import subword_twinloss as prev
import subword_sibling as base
import sibling_tree as net
import sibling_probe as probe
from subword_common import HERE,digest,load,write,observations,vector,bind,fingerprint
from subword_countwords import store
import lexicon_model as lex
import mentor_teacher as task
import mentor_probe as policy

SPEC=HERE.parent/'tasks/00325-subword-mentor.json'
MODULES=sorted(set(prev.MODULES+['mentor_teacher','mentor_probe','test_subword_mentor','audit337',
                                'subword_mentor','lexicon_model']))


def inputs(root,p):
    orig,x,r,val,tst,old,panels=prev.inputs(p)
    cfg=bind(p[257],SPEC,MODULES)
    cfg.update({k:v for k,v in orig.items() if k not in cfg})
    f=root/'exp_00326/001_lexicon'
    info=load(f/'verified.json')
    assert info==load(f/'scores.json') and info['decision']=='success'
    assert info['setup']==digest(f/'setup.json')
    meta=load(f/'setup.json')
    assert meta['code']['lexicon_model']==cfg['code']['lexicon_model']
    assert meta['f257']==cfg['f257'] and meta['f313']==cfg['f313']
    for k in ('Adjacent','Adjacent-weights'):
        assert digest(f/(k+'.npz'))==info['raw'][k]
    data=dict(np.load(f/'Adjacent-weights.npz'))
    t=task.Teacher(data)
    cfg.update(f326=digest(f/'verified.json'),fixed=digest(f/'Adjacent-weights.npz'),
               teacher_size=sum(v.size for v in data.values()),teacher_id=fp(t))
    return cfg,x,r,val,tst,old,panels,f,data,t


def fp(t):
    return fingerprint(torch.cat([v.flatten() for v in (t.idf,t.table,t.linear)]).cpu().numpy())


def check_reference(t,rows,panel,data,f):
    x=rows[:32,:,0].reshape(4096,16)
    ids=base.gpu(panel['ids'].reshape(-1,16).astype('i8'))
    m=lex.Code(data['idf'])
    m.load_state_dict({k:torch.from_numpy(v) for k,v in data.items()})
    source=torch.cat([x,ids],0)
    ref=m.emit(source.cpu().numpy())
    known=np.load(f/'Adjacent.npz')['scores'][0].reshape(768,512)
    np.testing.assert_allclose(known,ref[4096:],atol=1e-5,rtol=0)
    model=t(source).cpu().numpy()
    maxerr=float(np.max(np.abs(model-ref)))
    def top(y):
        ix=np.argsort(-y,axis=1,kind='stable')[:,:16]
        hot=np.zeros_like(y,dtype=bool)
        np.put_along_axis(hot,ix,True,axis=1)
        return hot
    hits=(top(ref)&top(model)).sum(1)/16
    assert maxerr<.001 and min(hits[:4096].mean(),hits[4096:].mean())>=.999
    a=x[:128].clone()
    base_y=t(a)
    a[0]=(a[0]+157)%10000
    changed=t(a)
    assert torch.equal(changed[1:],base_y[1:]) and not torch.equal(changed[0],base_y[0])
    return dict(worst=maxerr,train=float(hits[:4096].mean()),gallery=float(hits[4096:].mean()))


def qualify(p,cfg,x,val,tst,old,panels,t):
    gate.controls()
    task.controls()
    for panel in panels:prev.fg.controls(panel)
    for k in ('Start','Copy','Sibling'):
        m=prev.earlier(p,k)
        w=prev.breadth.edit(panels[0])
        a=base.measure(m,val,tst,w,old)
        with np.load(p[327]/(k+'.npz')) as ref:
            for name,z in a.items():np.testing.assert_array_equal(z,ref[name],strict=True)
        del a,m
    batch=x[0]
    for k in task.ARMS:
        m=net.fresh(p[314])
        a=task.Update(m,batch,t,k)
        assert base.state(m)==cfg['initial']
        assert all(not z.any() for values in a.opt.state.values() for z in values.values())
        loss=a(batch,base.gpu(0.)).clone()
        assert torch.isfinite(loss).all() and base.state(m)==cfg['initial']
        before=vector(m.teacher)
        after=a(batch,base.gpu(.0001))
        torch.testing.assert_close(loss,after,atol=1.e-4,rtol=1.e-4)
        torch.testing.assert_close(vector(m.teacher),torch.lerp(before,vector(m.tree),net.EMA),
                                   rtol=1e-6,atol=1e-8)
        assert not torch.equal(before,vector(m.tree)) and m.key[1].weight.grad.norm()>0
        assert m.predictor[0].weight.grad.norm()>0 and fp(t)==cfg['teacher_id']
        print(k,loss.tolist())
        del a,m
    cfg['observations']=observations(SPEC,{k:(0,v) for k,v in dict(cases=262144,mentor=4864,
                       earlier=3,state=3,pairs=128,local=1536,decision=5).items()})
def train(p,out,k,cfg,x,r,val,verify,t):
    m=net.fresh(p[314])
    assert base.state(m)==cfg['initial']
    path,log=out/(k+'.pt'),out/(k+'-updates.npy')
    if verify:
        info=load(out/'scores.json')['training'][k]
        assert digest(path)==info['weights'] and digest(log)==info['log']
        m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        assert base.validation(m,val)==info['checks'][str(info['steps'])]
        return m,info
    a=task.Update(m,x[0],t,k)
    assert base.state(m)==cfg['initial']
    torch.cuda.synchronize()
    start=time.monotonic()
    updates=torch.empty((len(x),9),device='cuda')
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
    p=prev.paths(root)
    cfg,x,r,val,tst,old,panels,f,data,t=inputs(root,p)
    out.mkdir(exist_ok=True,parents=True)
    if mode=='preflight':
        cfg['agreement']=check_reference(t,x,panels[0],data,f)
        print(cfg['agreement'])
        qualify(p,cfg,x,val,tst,old,panels,t)
        return write(out/'setup.json',cfg)
    known=load(out/'setup.json')
    assert known.pop('observations') and known.pop('agreement') and known==cfg
    verify=mode=='verify'
    raw,training,views,held,hit={},{},{},{},{}
    target=net.targets(t(base.gpu(tst.astype('i8')))).cpu().numpy()
    for k in ('Copy','Sibling',*task.ARMS):
        if k in task.ARMS:m,training[k]=train(p,out,k,cfg,x,r,val,verify,t)
        else:m=prev.earlier(p,k)
        before=base.state(m)
        a,views[k],held[k]=prev.metrics(m,val,tst,old,panels)
        assert before==base.state(m) and fp(t)==cfg['teacher_id']
        a['target']=target
        hit[k]=probe.neighbor_hits(a['pred'],target)
        views[k]['mentor_forecast']=probe.estimate(hit[k])
        raw[k]=store(out,k,a,verify)[0]
        print(k,[views[k][j]['intact']['estimate'] for j in ('f313','f328')],held[k].mean(),
              views[k]['pool']['intact']['precision'],hit[k].mean(),flush=True)
        del a,m
    arms={k:policy.rate(views,held,hit,k) for k in ('Neighbor','Visible')}
    res=dict(setup=digest(out/'setup.json'),training=training,raw=raw,views=views,arms=arms,
             decision=arms['Neighbor']['decision'])
    if any(v['steps']<8192 for v in training.values()):res.update(decision='negative',stopped=True)
    if verify:assert res==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),res)
    print(res['decision'],arms['Visible']['decision'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
