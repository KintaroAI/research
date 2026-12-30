"""F411. Continue the same model with an equal mix of two previous formats."""
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
from subword_common import HERE,bind,digest,load,observations,write
from subword_countwords import store
import subword_generations as parent
from subword_generations import base,ref,task,eq
import pairpractice_loss as pair

SPEC=HERE.parent/'tasks/00399-subword-pairpractice.json'
MODULES=parent.MODULES+['pairpractice_loss','subword_pairpractice','test_subword_pairpractice','audit411']


def comparison(p,initial,panels):
    groups={}
    for tag in task.ARMS:
        with np.load(p[403]/(tag+'.npz')) as z:a=dict(z)
        eq(a['ids'],initial['ids'])
        eq(a['oldwire'],initial['oldwire'])
        eq(a['middlewire'],initial['wire'])
        stats,reads=task.measure(a,initial)
        saved=load(p[403]/'verified.json')['results'][tag]
        assert stats==saved['read']
        ok={}
        for name in ref.task.TESTS:
            group=panels[3 if name.startswith('Long') else 2]
            d=group['Gap' if name.endswith('Gap') else 'Contiguous']
            _,h=ref.order.score(a[name],d['perm'])
            assert saved['order'][name]==int(h.sum())
            ok[name]=h
        groups[tag]=reads,ok
    return groups


def inputs(root):
    old,p,x,rate,val,test,initial=parent.inputs(root,False)
    z=p[403]=root/'exp_00403/001_generations'
    setup=load(z/'setup.json')
    assert setup.pop('observations') and setup==old
    report=load(z/'verified.json')
    assert report==load(z/'scores.json') and report['setup']==digest(z/'setup.json')
    for k,v in report['raw'].items():assert v==digest(z/(k+'.npz'))
    cfg=bind(p[257],SPEC,MODULES)
    cfg.update(f403=digest(z/'verified.json'),f396=old['f396'],data=old['data'],
               initial=old['initial'],rate=old['rate'])
    groups=comparison(p,initial,test)
    return cfg,p,x,rate,val,test,initial,groups


def source(p):
    roots=pair.Pair(parent.source(p,'First'),parent.source(p,'Latest'))
    sources=load(p[403]/'verified.json')['training']
    assert base.state(roots.first)==sources['First']['source']
    assert base.state(roots.latest)==sources['Latest']['source']
    return roots


def qualify(p,cfg,batch):
    pair.controls()
    task.controls()
    fixed=source(p)
    checksum=base.state(fixed)
    m=parent.student(p)
    ids=batch[:,64:].contiguous()
    with torch.no_grad(),sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        roots=fixed.tree(ids)[-1]
        for start,teacher in [(0,fixed.first),(16,fixed.latest)]:
            part=ids[start:start+16]
            assert torch.equal(roots[start:start+16],teacher.tree(part)[-1])
            other=ids.clone()
            other[start:start+16]=(part+23)%10000
            a=fixed.tree(other)[-1]
            assert torch.equal((a!=roots).flatten(1).any(1),(ids!=other).any(1))
        ordinary=task.scale.objective(m,batch,'Both')[0]
        node=roots
        for level in (3,2,1):node=m.tree.expand(node,level)
        loss=torch.nn.functional.cross_entropy(m.tree.read(node).float().flatten(0,1),ids.flatten())
    step=ref.task.Update(m,fixed,batch,'Practice')
    assert base.state(m)==cfg['initial']
    result=step(batch,base.gpu(.0001)).clone()
    torch.testing.assert_close(result[16],loss)
    torch.testing.assert_close(result[0],ordinary+.25*loss)
    assert torch.isfinite(result).all() and base.state(m)!=cfg['initial']
    assert all(v.grad is None for v in fixed.parameters()) and base.state(fixed)==checksum
    assert m.tree.base.table.weight.grad.norm()>0 and m.predictor[0].weight.grad.norm()>0


def train(m,p,k,x,rate,val,out,replay):
    fixed=source(p)
    checksum=base.state(fixed)
    log,model=out/(k+'.npy'),out/(k+'.pt')
    if replay:
        entry=load(out/'scores.json')['training'][k]
        assert digest(log)==entry['log'] and digest(model)==entry['weights']
        m.load_state_dict(torch.load(model,map_location='cpu',weights_only=True))
        assert entry['checks'][str(entry['steps'])]==base.validation(m,val)
    else:
        before=base.state(m)
        update=ref.task.Update(m,fixed,x[0],'Practice')
        assert before==base.state(m)
        scores=torch.empty((len(x),17),device='cuda')
        checks={}
        start=time.monotonic()
        for j in range(len(x)+1):
            if j:scores[j-1]=update(x[j-1],rate[j-1])
            if j in task.scale.CHECKS:
                assert torch.isfinite(scores[:j]).all()
                checks[str(j)]=base.validation(m,val)
                print(k,j,checks[str(j)],round(time.monotonic()-start,2),flush=True)
                if j==4096 and max(checks[z]['token'] for z in ('2048','4096'))<.9:break
        seconds=time.monotonic()-start
        np.save(log,scores[:j].cpu().numpy())
        torch.save(m.state_dict(),model)
        entry=dict(source=checksum,steps=j,seconds=seconds,checks=checks,weights=digest(model),log=digest(log))
    assert checksum==base.state(fixed)
    assert entry['source']==checksum
    return entry


def main(mode,out,root):
    torch.set_float32_matmul_precision('highest')
    out.mkdir(exist_ok=True,parents=True)
    setup=out/'setup.json'
    cfg,p,x,rate,val,test,initial,groups=inputs(root)
    original=parent.reference(p,test,initial)
    if mode=='preflight':
        qualify(p,cfg,x[0])
        counts=dict(reference=3,stream=len(x),reads=3,assignment=2,frozen=2,ordering=4,thresholds=7)
        cfg['observations']=observations(SPEC,{k:(0,v) for k,v in counts.items()})
        return write(setup,cfg)
    z=load(setup)
    assert z.pop('observations') and z==cfg
    replay=mode=='verify'
    m=parent.student(p)
    assert base.state(m)==cfg['initial']
    training=train(m,p,'Pair',x,rate,val,out,replay)
    a,hits=ref.evaluate(m,test)
    a['middlewire']=initial['wire']
    a['middle']=base.reader.receive(m.tree,a['middlewire'],16,3)[1]
    raw=store(out,'Pair',a,replay)[0]
    read,whole=task.measure(a,initial)
    order={t:int(h.sum()) for t,h in hits.items()}
    delta={t:ref.task.scalechange(h,original[t]) for t,h in hits.items()}
    changes=[read[t]['delta'] for t in ('old','middle')]+[delta[t] for t in ref.task.TESTS[:2]]
    status=task.status(training['steps'],min(v.mean() for v in whole.values()),
                       *(hits[t].mean() for t in ref.task.TESTS[:2]),changes)
    diff={}
    for tag,(before,orders) in groups.items():
        d={t:task.changes(whole[t],before[t]) for t in task.WRITES}
        d.update({t:ref.task.scalechange(h,orders[t]) for t,h in hits.items()})
        diff[tag]=d
    decision=pair.decision(status,diff['Latest']['old'],diff['Latest']['middle'])
    result=dict(read=read,order=order,delta=delta,status=status)
    report=dict(setup=digest(setup),training={'Pair':training},raw={'Pair':raw},results={'Pair':result},
                diff=diff,decision=decision)
    if replay:assert report==load(out/'scores.json')
    write(out/('verified.json' if replay else 'scores.json'),report)
    print('Pair',decision,[read[t]['exact'] for t in task.WRITES],order,flush=True)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
