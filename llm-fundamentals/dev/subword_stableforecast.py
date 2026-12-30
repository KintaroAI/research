"""F396. Preserve an old tree archive while forecasting at two scales."""
from pathlib import Path
import sys
import time
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
import numpy as np
from subword_common import HERE,bind,digest,load,observations,write
from subword_countwords import store
import subword_scales as ref
from subword_scales import old,base,prior,order
import stableforecast_loss as task

SPEC=HERE.parent/'tasks/00384-subword-stableforecast.json'
MODULES=ref.MODULES+['subword_stableforecast','stableforecast_loss','audit396','test_subword_stableforecast']
eq=np.testing.assert_array_equal


def inputs(root,check):
    c,p,x,lr,norm,low,high,tests=ref.inputs(root,check)
    cfg=bind(p[257],SPEC,MODULES)
    d=p[373]=root/'exp_00373/001_scales'
    doc=load(d/'setup.json')
    assert doc.pop('observations') and doc==c
    r=load(d/'verified.json')
    assert r==load(d/'scores.json') and r['decision']=='success' and digest(d/'setup.json')==r['setup']
    assert digest(d/'Both.pt')==r['training']['Both']['weights']
    for key,h in r['raw'].items():assert digest(d/(key+'.npz'))==h
    cfg.update(f373=digest(d/'verified.json'),f354=c['f354'],data=c['data'],rate=c['rate'],initial=c['initial'])
    with np.load(p[354]/'Split.npz') as z:
        saved=dict(ids=z['ids'],oldwire=z['wire'],original=z['new'])
    assert saved['ids'].shape==(2048,64)
    with np.load(d/'Start-Memory.npz') as z:
        eq(saved['ids'],z['ids'])
        eq(saved['oldwire'],z['wire'])
        eq(saved['original'],z['split'])
    return cfg,p,x,lr,tests[0],(saved,norm,low,high)


def student(p,k):
    m=old.reopen(p,'Split')
    if k=='Both':
        m.load_state_dict(torch.load(p[373]/'Both.pt',map_location='cpu',weights_only=True))
    if k=='Fixed':m.tree.requires_grad_(False)
    return m


@torch.no_grad()
def evaluate(m,test):
    saved,norm,low,high=test
    wire,new=base.history(m,saved['ids'])
    recovered=base.reader.receive(m.tree,saved['oldwire'],16,3)[1]
    raw=dict(**saved,wire=wire,new=new,old=recovered)
    hit={}
    for long,parts in [(False,low),(True,high)]:
        def encode(x):
            if long:return prior.write32(m,x.reshape(-1,32))
            return base.reader.send(m.tree,x.reshape(-1,16),16)[0]
        z=base.gpu(base.values(encode(norm)))
        for label in ('Contiguous','Gap'):
            d=parts[label]
            x=encode(d['ids'])
            score=prior.task.crossing(*prior.vectors(m,x,z,False),False)
            tag=('Long' if long else 'Short')+label
            raw[tag]=score
            _,hit[tag]=order.score(score,d['perm'])
    return raw,hit


def reference(p,test):
    a,h=evaluate(student(p,'Both'),test)
    with np.load(p[373]/'Both-Memory.npz') as z:
        for key in ('new','wire','ids'):eq(a[key],z[key])
        eq(a['old'],z['split'])
    for name in task.TESTS:
        with np.load(p[373]/('Both-'+name+'.npz')) as z:
            eq(a[name],z['Direct' if name.startswith('Long') else 'links'])
    print('Both checkpoint matches all four ordering panels and both reads',flush=True)
    return a,h


def rehearse(cfg,p,x):
    task.controls()
    frozen=old.reopen(p,'Split').tree.requires_grad_(False)
    source=base.state(frozen)
    ids=x[:,64:].contiguous()
    raw=base.reader.send(frozen,ids.cpu().numpy(),16)[0]
    packed=base.reader.unpack(raw,16,'cuda')
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        m=student(p,'Practice')
        y=task.old_loss(m,frozen,ids)
        gradient=torch.autograd.grad(y,m.tree.base.table.weight)[0]
        assert torch.isfinite(gradient).all() and gradient.norm()>0
        with torch.no_grad():
            node=packed
            for d in (3,2,1):node=frozen.expand(node,d)
            value=torch.nn.functional.cross_entropy(frozen.read(node).float().flatten(0,1),ids.flatten())
            torch.testing.assert_close(y,value)
            original=ref.task.objective(m,x,'Both')[0]
    del m
    for arm in task.ARMS:
        m=student(p,arm)
        update=task.Update(m,frozen,x,arm)
        assert base.state(m)==cfg['initial']
        score=update(x,base.gpu(.0001)).clone()
        assert torch.isfinite(score).all() and base.state(m)!=cfg['initial']
        torch.testing.assert_close(score[0],original+(.25*value if arm=='Practice' else 0.))
        assert (source==base.state(m.tree))==(arm=='Fixed')
        assert base.state(frozen)==source and all(q.grad is None for q in frozen.parameters())
        assert m.previous[0].weight.grad.norm()>0 and m.predictor[0].weight.grad.norm()>0
        assert all(q.grad is None for q in m.teacher.parameters())
        if arm=='Fixed':assert all(q.grad is None for q in m.tree.parameters())
        print(arm,'matched terms and frozen state',flush=True)
        del update,m


def train(m,p,k,x,rate,val,out,replay):
    fixed=old.reopen(p,'Split').tree.requires_grad_(False)
    checksum=base.state(fixed)
    assert base.state(m.tree)==checksum
    log,model=out/(k+'.npy'),out/(k+'.pt')
    if replay:
        entry=load(out/'scores.json')['training'][k]
        assert digest(log)==entry['log'] and digest(model)==entry['weights']
        m.load_state_dict(torch.load(model,map_location='cpu',weights_only=True))
        assert entry['checks'][str(entry['steps'])]==base.validation(m,val)
    else:
        before=base.state(m)
        update=task.Update(m,fixed,x[0],k)
        assert before==base.state(m)
        scores=torch.empty((len(x),17),device='cuda')
        checks={}
        start=time.monotonic()
        for j in range(len(x)+1):
            if j:scores[j-1]=update(x[j-1],rate[j-1])
            if j in ref.task.CHECKS:
                assert torch.isfinite(scores[:j]).all()
                checks[str(j)]=base.validation(m,val)
                print(k,j,checks[str(j)],round(time.monotonic()-start,2),flush=True)
                if j==4096 and max(checks[z]['token'] for z in ('2048','4096'))<.9:break
        seconds=time.monotonic()-start
        np.save(log,scores[:j].cpu().numpy())
        torch.save(m.state_dict(),model)
        entry=dict(steps=j,seconds=seconds,checks=checks,weights=digest(model),log=digest(log))
    assert checksum==base.state(fixed)
    assert (base.state(m.tree)==checksum)==(k=='Fixed')
    return entry


def main(mode,out,root):
    torch.set_float32_matmul_precision('highest')
    out.mkdir(exist_ok=True,parents=True)
    setup=out/'setup.json'
    cfg,p,x,rate,val,test=inputs(root,mode=='preflight')
    if mode=='preflight':
        m=old.reopen(p,'Split')
        raw,restored=base.history(m,test[0]['ids'])
        eq(raw,test[0]['oldwire'])
        eq(restored,test[0]['original'])
        reference(p,test)
        rehearse(cfg,p,x[0])
        counts=dict(history=2,batches=len(x),forecasts=4,objectives=2,protection=2,orders=4,decisions=7)
        cfg['observations']=observations(SPEC,{k:(0,v) for k,v in counts.items()})
        return write(setup,cfg)
    z=load(setup)
    assert z.pop('observations') and z==cfg
    replay=mode=='verify'
    raw,training,results,hits={},{},{},{}
    for k in ('Both',*task.ARMS):
        if k=='Both':
            a,hits[k]=reference(p,test)
        else:
            m=student(p,k)
            assert base.state(m)==cfg['initial']
            training[k]=train(m,p,k,x,rate,val,out,replay)
            a,hits[k]=evaluate(m,test)
            if k=='Fixed':
                eq(a['oldwire'],a['wire'])
                eq(a['original'],a['new'])
                eq(a['original'],a['old'])
            del m
        raw[k]=store(out,k,a,replay)[0]
        q=results[k]=dict(read=task.recovery(a),order={j:int(v.sum()) for j,v in hits[k].items()})
        if k!='Both':
            q.update(task.decision(q['read'],hits[k],hits['Both']))
            if training[k]['steps']<len(x):q['status']='negative'
        print(k,q['read'],q['order'],flush=True)
    diff={j:task.scalechange(hits['Practice'][j],hits['Fixed'][j]) for j in task.TESTS}
    report=dict(setup=digest(setup),training=training,raw=raw,results=results,diff=diff,
                decision=results['Practice']['status'])
    if replay:assert report==load(out/'scores.json')
    write(out/('verified.json' if replay else 'scores.json'),report)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
