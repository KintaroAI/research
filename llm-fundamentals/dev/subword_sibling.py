"""F327. Train and replay the two objectives with matched moving targets."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

import breadth_probe as breadth
import sibling_probe as probe
import sibling_tree as net
import subword_open as reader
from subword_common import HERE,bind,load,digest,fingerprint,observations,stream,vector,write
from subword_recursion import panel

SPEC=HERE.parent/'tasks/00315-subword-sibling.json'
MODULES=['subword_sibling','sibling_tree','sibling_probe','audit327','test_subword_sibling',
         'subword_tree','subword_codec','subword_open','subword_precision','subword_dense',
         'subword_recursion','breadth_probe']


def inputs(f257,f313,f314):
    meta=bind(f257,SPEC,MODULES)
    assert '3090' in meta['device']
    for n,path in ((313,f313),(314,f314)):
        r=load(path/'verified.json')
        assert r==load(path/'scores.json') and r['decision']=='success'
        assert r['setup']==digest(path/'setup.json')
        assert load(path/'setup.json')['f257']==meta['f257']
        meta[f'f{n}']=digest(path/'verified.json')
        if n==313:
            assert digest(path/'panel.npz')==r['raw']
            assert not any(s['hits'] for s in r['training'].values())
            with np.load(path/'panel.npz') as packet:
                data={k:packet[k] for k in ('ids','markers','pos','neutral')}
        else:
            for kind,key in [('pt','weights'),('npz','raw')]:
                assert digest(path/('Eight.'+kind))==r['updates']['Eight'][key]
    starts,rows,rates=net.schedule(stream(f257,'train'))
    val,test=(panel(f257,k) for k in ('validation','report'))
    words=breadth.edit(data)
    model=net.fresh(f314)
    count=lambda m:sum(p.numel() for p in m.parameters())
    meta.update(start=fingerprint(starts),training=fingerprint(rows),lr=fingerprint(rates),
                val=fingerprint(val),report=fingerprint(test),gallery=fingerprint(words),
                initial=state(model),parameters=dict(tree=count(model.tree),teacher=count(model.teacher),
                    total=count(model)),steps=net.STEPS,records=len(starts),subwords=len(starts)*64)
    return meta,torch.as_tensor(rows.astype('i8'),device='cuda'),torch.as_tensor(rates,device='cuda'),val,test,words,data['pos']


def state(model):
    return fingerprint(vector(model).cpu().numpy())


def values(w):
    return np.ascontiguousarray(w).view('<f2').astype('f4').reshape(-1,512)


def gpu(x):
    return torch.as_tensor(x,device='cuda')


@torch.no_grad()
def history(model,test):
    wire,_=reader.send(model.tree,test,16)
    read=reader.receive(model.tree,wire,16,3)[1]
    return wire, read


@torch.no_grad()
def validation(model,val):
    _,read=history(model,val)
    x=val.reshape(-1,16)
    m=reader.send(model.tree,x,16)[0]
    future=model.predict(gpu(values(m))).cpu().numpy()
    other=reader.send(model.teacher,x,16)[0]
    goal=net.targets(gpu(values(other))).cpu().numpy()
    score=probe.neighbor_hits(future,goal)
    return dict(token=float(np.mean(read==val)), exact=float((read==val).all(1).mean()),
                adjacent=float(score.mean()),pred_dim=probe.dim(future),teacher_dim=probe.dim(goal))


@torch.no_grad()
def measure(model,val,test,words,old):
    tree=model.tree
    history_wire,read=history(model,test)
    oldread=reader.receive(tree,old,16,3)[1]
    donor=reader.receive(tree,np.roll(history_wire,1024,axis=0),16,3)[1]
    np.testing.assert_array_equal(donor,np.roll(read,1024,axis=0))
    wire,_=reader.send(tree,words.reshape(-1,16),16)
    raw=values(wire)
    valid=values(reader.send(tree,val.reshape(-1,16),16)[0])
    key=lambda z:model.key(gpu(z)).half().cpu().numpy()
    p=reader.receive(tree,wire[:768],16,1)[1]
    np.testing.assert_array_equal(reader.receive(tree,wire[:768][::-1].copy(),16,1)[1],p[::-1])
    z=test.reshape(-1,16)
    own=values(reader.send(tree,z,16)[0])
    other=values(reader.send(model.teacher,z,16)[0])
    return dict(ids=test.astype('<u2'),wire=history_wire,new=read,old=oldread,donor=donor,
                raw=raw.astype('<f2'),rawvalid=valid.astype('<f2'),key=key(raw),keyvalid=key(valid),
                open16=p,pred=model.predict(gpu(own)).cpu().numpy(),
                other=net.targets(gpu(other)).cpu().numpy())


def check_optim(f314,meta,rows):
    batch=rows[0]
    for arm in net.ARMS:
        m=net.fresh(f314)
        assert state(m)==meta['initial'] and state(m.teacher)==state(m.tree)
        x=batch[:,0].contiguous().reshape(-1,16)
        with torch.no_grad():
            control=net.branches(m.tree,x)
            for side in (0,1):
                edited=x.clone()
                edited[side::2]=(x[side::2]+179)%10000
                changed=net.branches(m.tree,edited)
                assert torch.equal(changed[1-side::2],control[1-side::2])
                assert (changed[side::2]!=control[side::2]).any(1).all()
        step=net.Update(m,batch,arm)
        assert state(m)==meta['initial']
        assert all(not a.any() for g in step.opt.state.values() for a in g.values())
        before=vector(m.teacher)
        key=vector(m.key)
        loss=step(batch,gpu(0.)).clone()
        assert state(m)==meta['initial'] and torch.isfinite(loss).all()
        v=step(batch,gpu(.0001))
        assert torch.isfinite(v).all()
        torch.testing.assert_close(loss,v,rtol=.0001,atol=.0001)
        assert all(p.grad is None and not p.requires_grad for p in m.teacher.parameters())
        assert not torch.equal(before,vector(m.tree))
        # Even a zero gradient permits AdamW decay on key weights in Copy.
        assert (m.key[1].weight.grad.norm().item()>0)==(arm!='Copy')
        torch.testing.assert_close(vector(m.teacher),torch.lerp(before,vector(m.tree),net.EMA),rtol=1e-6,atol=1e-8)
        print(arm,'first loss',loss.tolist(),'key movement',float((vector(m.key)-key).norm()))
        del m,step


def qualify(meta,f314,old,test,words,val,rows):
    probe.controls()
    model=net.fresh(f314)
    data=measure(model,val,test,words,old)
    x=words[0].reshape(-1,16)
    summary=dict(new=float((test==data['new']).all(1).mean()),excerpt=float((x==data['open16']).all(1).mean()),
                 donor=float((test==data['donor']).mean()))
    with np.load(f314/'Eight.npz') as z:
        summary['archived']=float((z['ids']==z['pred'][3,0]).all(1).mean())
    print('Preflight',summary)
    assert summary['new']>=.85 and abs(summary['new']-summary['archived'])<=.01
    assert summary['donor']<=.05 and summary['excerpt']>.95
    check_optim(f314,meta,rows)
    checks=dict(sources=3,history=2048,excerpt=768,isolation=128,update=3,choice=768,donor=2048,decision=7)
    meta.update(alignment=summary,observations=observations(SPEC,{k:(0,v) for k,v in checks.items()}))


def train(out,f314,arm,meta,rows,rates,val,verify):
    m=net.fresh(f314)
    assert state(m)==meta['initial']
    weights,log=out/(arm+'.pt'),out/(arm+'-steps.npy')
    if verify:
        stats=load(out/'scores.json')['training'][arm]
        assert digest(weights)==stats['weights'] and digest(log)==stats['log']
        m.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
        assert validation(m,val)==stats['checks'][str(stats['steps'])]
        return m,stats
    step=net.Update(m,rows[0],arm)
    assert state(m)==meta['initial']
    torch.cuda.synchronize()
    start=time.monotonic()
    trajectory=torch.empty((len(rows),9),device='cuda')
    checks={}
    for i in range(len(rows)+1):
        if i:
            trajectory[i-1].copy_(step(rows[i-1],rates[i-1]))
        if i in net.CHECKS:
            assert torch.isfinite(trajectory[:i]).all()
            checks[str(i)]=validation(m,val)
            print(arm,i,checks[str(i)],round(time.monotonic()-start,2),flush=True)
            if i==4096 and max(checks[k]['token'] for k in ('2048','4096'))<.9:
                break
    stats=dict(seconds=time.monotonic()-start,steps=i,checks=checks)
    torch.save(m.state_dict(),weights)
    np.save(log,trajectory[:i].cpu().numpy())
    stats.update(weights=digest(weights),log=digest(log))
    return m,stats


def main(mode,out,f257,f313,f314):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    meta,rows,rates,val,test,words,pos=inputs(f257,f313,f314)
    with np.load(f314/'Eight.npz') as f:
        old=f['wire3']
        np.testing.assert_array_equal(f['ids'],test)
    if mode=='preflight':
        out.mkdir(parents=True,exist_ok=True)
        qualify(meta,f314,old,test,words,val,rows)
        return write(out/'setup.json',meta)
    setup=load(out/'setup.json')
    assert setup.pop('observations') and setup.pop('alignment') and setup==meta
    verify=mode=='verify'
    training,raw,scores,units={},{},{},{}
    for arm in ('Start',*net.ARMS):
        if arm=='Start':
            model=net.fresh(f314)
        else:
            model,training[arm]=train(out,f314,arm,meta,rows,rates,val,verify)
        before=state(model)
        a=measure(model,val,test,words,old)
        assert before==state(model)
        path=out/(arm+'.npz')
        if verify:
            with np.load(path) as z:
                assert set(z)==set(a)
                for k,v in a.items():
                    np.testing.assert_array_equal(z[k],v,strict=True)
        else:
            with path.open('xb') as f:np.savez(f,**a)
        raw[arm]=digest(path)
        s,units[arm]=probe.summarize(a,words[0],pos)
        scores[arm]=s
        print(arm,'group',s['key']['intact']['estimate'],'joint',s['key']['joint']['estimate'],
              'neighbor',s['forecast']['estimate'],'exact',s['new']['exact']['estimate'],flush=True)
        del a,model
    result=dict(setup=digest(out/'setup.json'),training=training,raw=raw,scores=scores,
                **probe.decision(scores,units))
    if min(v['steps'] for v in training.values())<net.STEPS:
        result.update(decision='negative',stopped=True)
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print(result['decision'],result['verdicts'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==6
    main(sys.argv[1],*map(Path,sys.argv[2:]))
