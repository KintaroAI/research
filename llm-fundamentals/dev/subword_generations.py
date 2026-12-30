"""F403. Does one writer snapshot protect the generation before it?"""
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel

from subword_common import HERE,bind,digest,load,observations,write,fingerprint,stream
from subword_countwords import store
import subword_stableforecast as ref
from subword_stableforecast import base,old
import generation_probe as task

SPEC=HERE.parent/'tasks/00391-subword-generations.json'
MODULES=ref.MODULES+['generation_probe','subword_generations','test_subword_generations','audit403']
eq=np.testing.assert_array_equal


def inputs(root,check):
    prev,p,x,rate,val,test=ref.inputs(root,False)
    del x
    f=p[396]=root/'exp_00396/001_stableforecast'
    c=load(f/'setup.json')
    assert c.pop('observations') and prev==c
    report=load(f/'verified.json')
    assert report==load(f/'scores.json') and report['decision']=='success'
    assert digest(f/'setup.json')==report['setup']
    for tag,h in report['raw'].items():assert digest(f/(tag+'.npz'))==h
    assert digest(f/'Practice.pt')==report['training']['Practice']['weights']
    with np.load(f/'Practice.npz') as z:initial=dict(z)
    for key in ('oldwire','ids','original'):eq(initial[key],test[0][key])
    initial['middle']=initial['new']
    train=stream(p[257],'train')
    vocab=[bytes.fromhex(x) for x in load(p[257]/'pieces.json')]
    excluded,_,lr=task.scale.schedule(train,vocab)
    assert fingerprint(excluded)==load(p[373]/'setup.json')['starts']
    eq(lr,rate.cpu().numpy())
    starts,data=task.schedule(train,vocab,excluded,check)
    cfg=bind(p[257],SPEC,MODULES)
    cfg.update(f396=digest(f/'verified.json'),f354=c['f354'],f373=c['f373'],
               initial=base.state(student(p)),starts=fingerprint(starts),
               data=fingerprint(data),rate=fingerprint(lr))
    return cfg,p,base.gpu(data.astype('i8')),rate,val,test,initial


def student(p):
    m=old.reopen(p,'Split')
    m.load_state_dict(torch.load(p[396]/'Practice.pt',map_location='cpu',weights_only=True))
    return m


def source(p,arm):
    assert arm in task.ARMS
    return (student(p) if arm=='Latest' else old.reopen(p,'Split')).tree.requires_grad_(False)


def reference(p,test,initial):
    fresh,hit=ref.evaluate(student(p),test)
    for k,arr in fresh.items():eq(initial[k],arr)
    return hit


def qualify(p,cfg,test,batch,initial):
    task.controls()
    reference(p,test,initial)
    for arm in task.ARMS:
        m=student(p)
        fixed=source(p,arm)
        root=initial['wire' if arm=='Latest' else 'oldwire']
        snapshot=base.state(fixed)
        assert (base.state(m.tree)==snapshot)==(arm=='Latest')
        eq(base.reader.send(fixed,initial['ids'],16)[0],root)
        ids=initial['ids'][:512]
        other=base.reader.receive(m.tree,np.roll(root[:512],1,axis=0),16,3)[1]
        assert (other==ids).all(1).mean()<.01
        edited=batch[:,64:].contiguous()
        wire=base.reader.send(fixed,edited.cpu().numpy(),16)[0]
        z=base.reader.unpack(wire,16,'cuda')
        with torch.no_grad(),sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
            for depth in [3,2,1]:z=m.tree.expand(z,depth)
            loss=torch.nn.functional.cross_entropy(m.tree.read(z).float().flatten(0,1),edited.flatten())
            received=task.scale.objective(m,batch,'Both')[0]
        update=ref.task.Update(m,fixed,batch,'Practice')
        assert base.state(m)==cfg['initial']
        assert not any(buf.any() for state in update.opt.state.values() for buf in state.values())
        orig=base.state(m.tree)
        log=update(batch,base.gpu(.0001)).clone()
        torch.testing.assert_close(log[16],loss)
        torch.testing.assert_close(log[0],received+.25*loss)
        assert torch.isfinite(log).all() and orig!=base.state(m.tree)
        assert m.tree.base.table.weight.grad.norm()>0 and m.predictor[0].weight.grad.norm()>0
        assert all(v.grad is None for v in fixed.parameters()) and snapshot==base.state(fixed)
        print(arm,'matched snapshot, gradient and read checks',flush=True)
        del update,fixed,m


def train(m,p,k,x,rate,val,out,replay):
    fixed=source(p,k)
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
    assert entry['source']==checksum and base.state(m.tree)!=checksum
    return entry


def main(mode,out,root):
    torch.set_float32_matmul_precision('highest')
    out.mkdir(exist_ok=True,parents=True)
    setup=out/'setup.json'
    cfg,p,x,rate,val,test,initial=inputs(root,mode=='preflight')
    if mode=='preflight':
        qualify(p,cfg,test,x[0],initial)
        counts=dict(checkpoint=3,stream=len(x)*16,read=2,forecasts=4,frozen=2,thresholds=7,swapped=2)
        cfg['observations']=observations(SPEC,{k:(0,v) for k,v in counts.items()})
        return write(setup,cfg)
    recorded=load(setup)
    assert recorded.pop('observations') and recorded==cfg
    start=reference(p,test,initial)
    replay=mode=='verify'
    raw,training,results,hits,mem={},{},{},{},{}
    for k in task.ARMS:
        m=student(p)
        assert base.state(m)==cfg['initial']
        training[k]=train(m,p,k,x,rate,val,out,replay)
        a,hits[k]=ref.evaluate(m,test)
        a['middlewire']=initial['wire']
        a['middle']=base.reader.receive(m.tree,a['middlewire'],16,3)[1]
        del m
        raw[k]=store(out,k,a,replay)[0]
        read,mem[k]=task.measure(a,initial)
        order={t:int(h.sum()) for t,h in hits[k].items()}
        delta={t:ref.task.scalechange(h,start[t]) for t,h in hits[k].items()}
        changes=[read[t]['delta'] for t in ('old','middle')]+[delta[t] for t in ref.task.TESTS[:2]]
        status=task.status(training[k]['steps'],min(v.mean() for v in mem[k].values()),
                           *(hits[k][t].mean() for t in ref.task.TESTS[:2]),changes)
        results[k]=dict(read=read,order=order,delta=delta,status=status)
        print(k,status,[read[t]['exact'] for t in task.WRITES],order,flush=True)
    diff={t:task.changes(mem['Latest'][t],mem['First'][t]) for t in task.WRITES}
    diff.update({t:ref.task.scalechange(h,hits['First'][t]) for t,h in hits['Latest'].items()})
    r=dict(setup=digest(setup),training=training,raw=raw,results=results,diff=diff,
           decision=results['Latest']['status'])
    if replay:assert r==load(out/'scores.json')
    write(out/('verified.json' if replay else 'scores.json'),r)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
