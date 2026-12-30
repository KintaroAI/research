"""F373. Can one shared forecast sustain child and parent representations?"""
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend

from subword_common import HERE,bind,digest,fingerprint,load,observations,stream,vector,write
from subword_countwords import store
import subword_sibling as base
import subword_relative as ref
import subword_longpieces as prior
import subword_ordering as old
import ordering_probe as order
import scale_heads as task

SPEC=HERE.parent/'tasks/00361-subword-scales.json'
MODULES=prior.MODULES+['subword_scales','test_subword_scales','audit373','scale_heads']


def inputs(root,checking):
    c,m,high,norm,q,low=prior.inputs(root)
    src=root/'exp_00371/001_longpieces'
    prev=load(src/'setup.json')
    assert prev.pop('observations') and prev==c
    r=load(src/'verified.json')
    assert r==load(src/'scores.json') and r['setup']==digest(src/'setup.json')
    for k,h in r['raw'].items():assert digest(src/(k+'.npz'))==h
    cfg=bind(root/'exp_00257/001_corpus',SPEC,MODULES)
    _,p,_,rate,*tests=ref.inputs(root)
    for i,name in [(354,'relative'),(359,'ordering'),(371,'longpieces')]:
        p[i]=root/f'exp_{i:05d}'/('001_'+name)
        cfg[f'f{i}']=digest(p[i]/'verified.json')
    assert p[359]==q and p[371]==src
    train=stream(p[257],'train')
    vocab=[bytes.fromhex(k) for k in load(p[257]/'pieces.json')]
    starts,data,rates=task.schedule(train,vocab,checking)
    assert float(rates[255])==float(rate[255]) and float(rates[-1])==float(rate[-1])
    cfg.update(initial=base.state(m),starts=fingerprint(starts),data=fingerprint(data),rate=fingerprint(rates))
    return cfg,p,base.gpu(data.astype('i8')),base.gpu(rates),norm,low,high,tests


def rehearse(p,cfg,batch):
    task.controls()
    m=old.reopen(p,'Split')
    clean=batch[:,:64].contiguous()
    with torch.no_grad(),sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        u=task.encode(m.tree,clean)
        edited=clean.clone()
        edited[:,32:]=(edited[:,32:]+3)%10000
        alt=task.encode(m.tree,edited)
        for a,b in zip(u,alt,strict=True):
            a,b=[v.reshape(32,2,-1) for v in (a,b)]
            assert torch.equal(a[:,0],b[:,0]) and not torch.equal(a[:,1],b[:,1])
        ref_loss=m.losses(torch.column_stack([batch,batch[:,0]*0]),'Split')[0]
    before=base.state(m.tree)
    first={}
    for arm in task.WEIGHT:
        m=old.reopen(p,'Split')
        a=task.Update(m,batch,arm)
        assert base.state(m)==cfg['initial'] and not any(
            b.any() for groups in a.opt.state.values() for b in groups.values())
        teacher=vector(m.teacher)
        y=a(batch,base.gpu(.0001)).clone()
        first[arm]=y
        assert torch.isfinite(y).all() and base.state(m.tree)!=before
        assert all(v.grad is None for v in m.teacher.parameters())
        assert m.previous[0].weight.grad.norm()>0 and m.predictor[0].weight.grad.norm()>0
        torch.testing.assert_close(vector(m.teacher),torch.lerp(teacher,vector(m.tree),task.net.EMA),
                                   rtol=1e-6,atol=1e-8)
        print('Practice',arm,float(y[0]),float(y[1]),flush=True)
        del a,m
    torch.testing.assert_close(first['Child'][0],ref_loss,rtol=1e-5,atol=1e-6)
    torch.testing.assert_close(first['Both'][0],(first['Parent'][0]+first['Child'][0])/2)
    for k in task.WEIGHT:torch.testing.assert_close(first[k][2:],first['Child'][2:])


@torch.no_grad()
def measure(m,p,norm,low,high,tests,initial):
    before=base.state(m)
    a,read,_=ref.ref.metrics(m,*tests[:-1])
    with np.load(p[354]/'Split.npz') as z:
        a['split']=base.reader.receive(m.tree,z['wire'],16,3)[1]
    correct=a['split']==a['ids']
    if initial:
        assert load(p[354]/'verified.json')['views']['Split']==read
        np.testing.assert_array_equal(a['new'],a['split'])
    read['split']=dict(token=float(correct.mean()),exact=float(correct.all(1).mean()))
    left=base.gpu(base.values(base.reader.send(m.tree,norm,16)[0]))
    right=base.gpu(base.values(prior.write32(m,norm.reshape(-1,32))))
    panels,arrays,hit={},{},{}
    for k,z in low.items():
        x=base.reader.send(m.tree,z['ids'].reshape(-1,16),16)[0]
        cost=prior.task.crossing(*prior.vectors(m,x,left,False),False)
        if initial:
            with np.load(p[359]/(k+'-Split.npz')) as prev:
                np.testing.assert_array_equal(cost,prev['StudentSplit'])
        name='Short'+k
        panels[name],hit[name]=order.score(cost,z['perm'])
        arrays[name]=dict(links=cost,perm=z['perm'])
    for k,z in high.items():
        raw,summary=prior.score(m,z,left,right)
        if initial:
            with np.load(p[371]/(k+'.npz')) as prev:
                for j,v in raw.items():np.testing.assert_array_equal(v,prev[j])
            assert load(p[371]/'verified.json')['panels'][k]==summary
        name='Long'+k
        panels[name]=summary
        arrays[name]=raw
        _,hit[name]=order.score(raw['Direct'],z['perm'])
    assert base.state(m)==before
    return dict(read=read,panels=panels),dict(Memory=a,**arrays),hit


def train(m,k,folder,x,r,val,verify):
    path,log=folder/(k+'.pt'),folder/(k+'-log.npy')
    if verify:
        info=load(folder/'scores.json')['training'][k]
        assert digest(path)==info['weights'] and digest(log)==info['log']
        m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        assert base.validation(m,val)==info['checks'][str(info['steps'])]
        return info
    before=base.state(m)
    fn=task.Update(m,x[0],k)
    assert base.state(m)==before
    start=time.monotonic()
    h=torch.empty((len(x),len(fn.result)),device='cuda')
    checkpoints={}
    for i in range(len(x)+1):
        if i:h[i-1]=fn(x[i-1],r[i-1])
        if i in task.CHECKS:
            assert torch.isfinite(h[:i]).all()
            checkpoints[str(i)]=base.validation(m,val)
            print(k,i,checkpoints[str(i)],round(time.monotonic()-start,2),flush=True)
            if i==4096 and max(checkpoints[j]['token'] for j in ('2048','4096'))<.9:break
    info=dict(seconds=time.monotonic()-start,steps=i,checks=checkpoints)
    torch.save(m.state_dict(),path)
    np.save(log,h[:i].cpu().numpy())
    return dict(**info,weights=digest(path),log=digest(log))


def decide(results,hits,k):
    contrasts={j:{s:order.interval(hits[k][s].astype('f8')-hits[j][s])
                  for s in ('ShortContiguous','LongContiguous')}
               for j in ('Child','Parent') if j!=k}
    lo,hi=[contrasts['Child'][s] for s in ('ShortContiguous','LongContiguous')]
    fresh=results[k]['read']['new']['exact']['estimate']
    intact=results[k]['panels']['LongContiguous']['recovery']['pieces']
    answer=task.rule(hits[k]['LongContiguous'].mean(),hits[k]['ShortContiguous'].mean(),
                     hi['mean'],lo['mean'],fresh,intact,hi['ci95'][0],lo['ci95'][0])
    return dict(decision=answer,contrasts=contrasts)


def main(mode,out,root):
    torch.set_float32_matmul_precision('highest')
    out.mkdir(exist_ok=True,parents=True)
    cfg,p,x,r,norm,low,high,tests=inputs(root,mode=='preflight')
    setup=out/'setup.json'
    if mode=='preflight':
        rehearse(p,cfg,x[0])
        m=old.reopen(p,'Split')
        assert base.validation(m,tests[0])==load(p[354]/'verified.json')['training']['Split']['checks']['8192']
        measure(m,p,norm,low,high,tests,True)
        cfg['observations']=observations(SPEC,{k:(0,v) for k,v in dict(schedules=len(x)*16,
                    frozen=2,updates=3,pieces=2,matching=1,panels=5,rules=8).items()})
        return write(setup,cfg)
    original=load(setup)
    assert original.pop('observations') and original==cfg
    verify=mode=='verify'
    raw,results,training,hits={},{},{},{}
    for k in ('Start',*task.WEIGHT):
        m=old.reopen(p,'Split')
        assert base.state(m)==cfg['initial']
        if k!='Start':training[k]=train(m,k,out,x,r,tests[0],verify)
        results[k],arrays,hits[k]=measure(m,p,norm,low,high,tests,k=='Start')
        for j,v in arrays.items():
            name=k+'-'+j
            raw[name]=store(out,name,v,verify)[0]
        print(k,{s:round(z.mean(),5) for s,z in hits[k].items()},flush=True)
        del m,arrays
    stopped=any(v['steps']<task.STEPS for v in training.values())
    checks={k:decide(results,hits,k) for k in ('Both','Parent')}
    s=dict(setup=digest(setup),training=training,raw=raw,results=results,stopped=stopped,
           checks=checks,decision='negative' if stopped else checks['Both']['decision'])
    if verify:assert s==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),s)
    print('Final',s['decision'],checks)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
