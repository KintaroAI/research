"""F388. Transfer copying and forecasting features to the same new readers."""
from pathlib import Path
import sys
import time
import numpy as np
import torch
from subword_common import HERE,bind,digest,fingerprint,load,stream,observations,write
from subword_countwords import store
import subword_switchboard as switch
import subword_sibling as base
import subword_ordering as original
import subword_twinloss as twin
import subword_arrange as former
import transferread_head as task

SPEC=HERE.parent/'tasks/00376-subword-transferread.json'
MODULES=switch.MODULES+['subword_transferread','transferread_head','audit388','test_subword_transferread']


def inputs(root):
    c,p,norm,head,dev,parts,old=switch.inputs(root)
    cfg=bind(p[257],SPEC,MODULES)
    q=p[384]=root/'exp_00384/001_switchboard'
    prev=load(q/'setup.json')
    for k,v in c.items():assert prev[k]==v
    s=load(q/'verified.json')
    assert s==load(q/'scores.json') and s['setup']==digest(q/'setup.json')
    cfg['f384']=digest(q/'verified.json')
    for k,h in s['raw'].items():assert digest(q/(k+'.npz'))==h
    reference=load(p[379]/'verified.json')
    path=p[379]/'inputs.npz'
    assert digest(path)==reference['raw']['inputs']
    with np.load(path) as z:starts,bad,steps=[z[k] for k in ('starts','bad','steps')]
    train=stream(p[257],'train')
    rows,gaps=task.placements(starts,train)
    ids=train[starts[:,None]+np.arange(112)]
    assert (gaps.reshape(-1,256).sum(1)==128).all()
    for h,text in enumerate((ids[:,24:88],task.prior.subset(ids))):
        np.testing.assert_array_equal(text.reshape(-1,4,16)[gaps==h],rows[gaps==h])
    a=load(p[327]/'setup.json')
    b=load(p[354]/'setup.json')
    assert a['training']==b['schedule'] and a['lr']==b['lr']
    assert base.state(twin.net.fresh(p[314]))==a['initial']
    assert base.state(original.prev.task.fresh(p[314]))==b['initial']
    assert base.state(twin.net.fresh(p[314]).tree)==base.state(original.prev.task.fresh(p[314]).tree)
    for n in (327,354):
        src=p[n]
        cfg[f'f{n}']=digest(src/'verified.json')
        info=load(src/'verified.json')
        assert info==load(src/'scores.json') and info['setup']==digest(src/'setup.json')
        for k in (('Copy','Sibling') if n==327 else ('Split',)):
            assert digest(src/(k+'.pt'))==info['training'][k]['weights'] and info['training'][k]['steps']==8192
    cfg.update(training=[fingerprint(v) for v in (starts,bad,steps,rows,gaps)],
               control=s['averages'],lr=fingerprint(task.prior.schedule()))
    for k in task.PAIR:parts['Old'+k]=old[k]
    return cfg,p,(norm,head,dev),parts,(starts,bad,steps,rows,gaps)


def get(p,k):
    return (original.reopen(p,k) if k=='Split' else twin.earlier(p,k)).eval()


def readback(cfg,p,parts):
    cfg['checks']={}
    for k in task.WRITERS:
        m=get(p,k)
        before=base.state(m)
        d=cfg['checks'][k]=switch.readback(m,parts)
        assert base.state(m)==before
        if k=='Split':assert d==load(p[384]/'setup.json')['report']
        print('Exact checks',k,[v['exact'] for v in d.values()],flush=True)


@torch.no_grad()
def reproduce(p,aux,parts):
    norm,head,dev=aux
    m=get(p,'Split')
    ref=original.packet(m,norm)[0]
    forecasts={k:switch.predict(m,head,ref,d) for k,d in dev.items()}
    settings=switch.policy.fit(forecasts)
    old=load(p[384]/'verified.json')
    assert settings==old['calibration']
    block={}
    for k in task.PAIR:
        data=parts['Old'+k]
        with np.load(p[379]/(k+'.npz')) as z:
            y=former.encode(m,data['ids'])
            np.testing.assert_array_equal(y,z['x'])
            _,actual=base.reader.receive(m.tree,y.reshape(-1,512).view('u1'),16,1)
            np.testing.assert_array_equal(actual,z['full'].reshape(-1,16))
            v=task.prior.scores(head.ff(base.gpu(y).float()).cpu().numpy(),'Link')
            np.testing.assert_array_equal(v['Link'],z['sLink'])
        a=block[k]=switch.predict(m,head,ref,parts[k])
        with np.load(p[384]/(k+'.npz')) as z:
            for field,b in a.items():np.testing.assert_array_equal(b,z[field])
    result=switch.policy.assess(block,settings)
    for k in ('averages','decision','accuracy','gaps'):assert result[k]==old[k]


def rehearse(cfg,p,train):
    task.prior.controls()
    _,bad,_,rows,gap=train
    labels=base.gpu(bad[:256])
    actual=base.gpu(gap[:256])
    ix=base.gpu(np.arange(256))
    cases=0
    for k in task.WRITERS:
        m=get(p,k)
        initial=base.state(m)
        z=base.gpu(former.encode(m,rows[:256]))
        first=task.make('cuda','One')
        with torch.no_grad():a,b=first.terms(z.float())
        for arm in task.arms(k):
            model=task.make('cuda',arm)
            assert base.state(first.ff)==base.state(model.ff)
            if arm!='One':
                assert base.state(model.second)==base.state(model.ff[-1])
                # No live autograd edges on the default stream before graph capture.
                with torch.no_grad():initial_logits=model.logits(z.float())
                for logits in initial_logits.chunk(2,dim=1):
                    torch.testing.assert_close(logits,a+b,rtol=1.e-6,atol=1.e-6)
            state=base.state(model)
            update=task.update(model,z,labels,actual,ix,arm)
            assert state==base.state(model)
            loss=update(ix,base.gpu(.0001)).clone()
            assert torch.isfinite(loss).all() and base.state(model)!=state
            assert model.ff[-1].weight.grad.norm()>0
            if arm!='One':
                assert model.second.weight.grad.norm()>0
                assert base.state(model.second)!=base.state(model.ff[-1])
            assert base.state(m)==initial and all(v.grad is None for v in m.parameters())
            cases+=1
            del model,update
    assert task.rule(.05,-.01,.01,-.019,.1,.02)=='success'
    assert task.rule(.05,-.01,.01,-.02)=='inconclusive'
    assert task.rule(.049,-.01,.01,-.01)=='negative'
    cfg['observations']=observations(SPEC,{k:(0,n) for k,n in dict(
        training=len(rows),panels=3840,teachers=3,readers=cases,recovered=6,rules=3).items()})


def fit(out,name,arm,table,device,verify):
    bad,steps,gap=device
    model=task.make('cuda',arm)
    path,log=out/(name+'.pt'),out/(name+'.npy')
    if verify:
        meta=load(out/'scores.json')['training'][name]
        assert digest(path)==meta['weights'] and digest(log)==meta['log']
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        return model.eval(),meta
    rates=base.gpu(task.prior.schedule())
    initial=base.state(model)
    update=task.update(model,table,bad,gap,steps[0],arm)
    assert initial==base.state(model)
    losses=torch.empty((len(steps),3),device='cuda')
    torch.cuda.synchronize()
    t=time.monotonic()
    for i in range(len(steps)):losses[i].copy_(update(steps[i],rates[i]))
    logdata=losses.cpu().numpy()
    seconds=time.monotonic()-t
    assert np.isfinite(logdata).all()
    np.save(log,logdata)
    torch.save(model.state_dict(),path)
    print(name,seconds,logdata[-256:].mean(0),flush=True)
    return model.eval(),dict(seconds=seconds,weights=digest(path),log=digest(log),initial=initial)


def main(mode,out,root):
    out.mkdir(exist_ok=True,parents=True)
    cfg,p,aux,parts,train=inputs(root)
    setup=out/'setup.json'
    readback(cfg,p,parts)
    if mode=='preflight':
        reproduce(p,aux,parts)
        rehearse(cfg,p,train)
        return write(setup,cfg)
    previous=load(setup)
    assert previous.pop('observations') and cfg==previous
    verify=mode=='verify'
    starts,bad,steps,rows,gap=train
    device=[base.gpu(x) for x in (bad,steps,gap)]
    scores={k:{} for k in parts}
    training,raw,wire={}, {}, {}
    def save(name,d):raw[name]=store(out,name,d,verify)[0]
    save('inputs',dict(starts=starts,wrong=bad,steps=steps,gap=gap))
    for k in task.WRITERS:
        student=get(p,k)
        init=base.state(student)
        table=None
        if not verify:
            table=torch.empty((len(rows),4,512),device='cuda',dtype=torch.float16)
            for i in range(0,len(rows),8192):
                table[i:i+8192].copy_(base.gpu(former.encode(student,rows[i:i+8192])))
                if i%65536==0:print(k,i,flush=True)
        heads={}
        for arm in task.arms(k):
            key=k+arm
            heads[arm],training[key]=fit(out,key,arm,table,device,verify)
        del table
        with torch.no_grad():
            for panel,d in parts.items():
                x=former.encode(student,d['ids'])
                wire[k+panel]=fingerprint(x)
                features=base.gpu(x).float()
                for arm,head in heads.items():
                    h=(head.ff(features),) if arm=='One' else head.outputs(features)
                    y=[u.cpu().numpy() for u in h]
                    scores[panel][k+arm]=task.combine(y)[0]
        assert init==base.state(student)
        del heads,student
    for part,d in scores.items():save(part,dict(perm=parts[part]['perm'],**d))
    stats=task.summarize(scores,{k:d['perm'] for k,d in parts.items()})
    report=dict(setup=digest(setup),training=training,raw=raw,wires=wire,**stats)
    if verify:assert report==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),report)
    for k,s in stats['summary'].items():print(k,s['means'],s['decision'],s['deployed'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
