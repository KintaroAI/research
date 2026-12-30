"""F366. Continue training from Split with identical copy targets and three distances."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

from subword_common import HERE,bind,digest,fingerprint,load,observations,stream,vector,write
from subword_countwords import store
import subword_ordering as prior
import subword_relative as ref
import subword_sibling as base
import sibling_tree as net
import distance_probe as task

SPEC=HERE.parent/'tasks/00354-subword-distance.json'
MODULES=prior.MODULES+['audit359','subword_distance','distance_probe','test_subword_distance','audit366']


def inputs(root,check):
    c,p,valid,parts=prior.inputs(root)
    cfg=bind(p[257],SPEC,MODULES)
    q=p[359]=root/'exp_00359/001_ordering'
    start=load(q/'setup.json')
    assert start.pop('observations') and c==start
    s=load(q/'verified.json')
    assert s==load(q/'scores.json') and s['setup']==digest(q/'setup.json')
    cfg['f359']=digest(q/'verified.json')
    for name in parts:
        for j in (name,name+'-Split'):assert digest(q/(j+'.npz'))==s['raw'][j]
        with np.load(q/(name+'.npz')) as z:
            for k,v in parts[name].items():np.testing.assert_array_equal(z[k],v)
    with np.load(p[348]/'panel.npz') as z:
        w=z['windows'][z['arrival'].ravel()[512:]]
        for gap in (8,32):parts['Gap'+str(gap)]=task.other(w,gap)
    cfg['panels']={k:{j:fingerprint(v) for j,v in d.items()} for k,d in parts.items()}
    _,_,_,rates,*tests=ref.inputs(root)
    train=stream(p[257],'train')
    blocked=np.array([b'\n' in bytes.fromhex(k) for k in load(p[257]/'pieces.json')])
    start,mask,packets=task.build(train,blocked)
    if check:task.validate(train,blocked,start,mask,packets)
    cfg.update(initial=base.state(prior.reopen(p,'Split')),starts=fingerprint(start),
               mask=fingerprint(mask),training={k:fingerprint(v) for k,v in packets.items()},
               rates=fingerprint(rates.cpu().numpy()))
    return cfg,p,rates,valid,parts,packets,tests


def chronicle(m,reference,parts,k,report):
    before=base.state(m)
    normalize=prior.packet(m,reference)[0]
    scores,raw={},{}
    correct=None
    for name,data in parts.items():
        t=scores[name]={}
        z,_=prior.packet(m,data['ids'])
        for label,source in [('Teacher','y'),('Student','x')]:
            matrices=prior.scoring(z,normalize,'Ordered' if k=='Blend' else 'Split',source)
            t[label]={}
            for method,x in matrices.items():
                if method=='Delta':continue
                tag=k if method=='Full' else method
                t[label][tag],hits=task.order.score(x,data['perm'])
                raw[name+'-'+label+'-'+tag]=x
                if name=='Gap' and label=='Student' and tag==k:correct=hits
                if k=='Split' and name in report['results']:
                    assert t[label][tag]==report['results'][name][label]['views']['Split']
    assert base.state(m)==before and correct is not None
    return scores,raw,correct


def qualify(cfg,p,rates,valid,parts,packets,tests):
    task.controls()
    m=prior.reopen(p,'Split')
    old=load(p[354]/'verified.json')
    a,v,_,_,d=ref.prev.measure(m,*tests[:-1])
    assert v==old['views']['Split']
    assert base.validation(m,tests[0])==old['training']['Split']['checks']['8192']
    with np.load(p[354]/'Split.npz') as z:
        for name,t in a.items():np.testing.assert_array_equal(t,z[name])
    report=load(p[359]/'verified.json')
    _,raw,_=chronicle(m,valid,parts,'Split',report)
    for name in report['results']:
        with np.load(p[359]/(name+'-Split.npz')) as z:
            for h in ('Student','Teacher'):
                np.testing.assert_array_equal(raw[name+'-'+h+'-Split'],z[h+'Split'])
    for k,data in packets.items():
        m=prior.reopen(p,'Split')
        batch=base.gpu(data[:32].astype('i8'))
        update=ref.task.Update(m,batch,'Split')
        # A continuation begins with a lagging teacher. Even a zero-rate
        # student step must advance that teacher exactly once.
        assert base.state(m)==cfg['initial']
        before=base.state(m.tree)
        initial=vector(m.teacher)
        first=update(batch,base.gpu(.0)).clone()
        assert base.state(m.tree)==before and torch.isfinite(first).all()
        prior_state=vector(m.teacher)
        assert not torch.equal(initial,prior_state)
        torch.testing.assert_close(prior_state,torch.lerp(initial,vector(m.tree),net.EMA),
                                   rtol=1.e-6,atol=1.e-8)
        update(batch,base.gpu(.0001))
        assert base.state(m.tree)!=before and not torch.equal(prior_state,vector(m.tree))
        assert all(v.grad is None for v in m.teacher.parameters())
        torch.testing.assert_close(vector(m.teacher),torch.lerp(prior_state,vector(m.tree),net.EMA),
                                   rtol=1.e-6,atol=1.e-8)
        print(k,'first loss',float(first[0]),flush=True)
        del update,m
    cfg['observations']=observations(SPEC,{k:(0,v) for k,v in dict(
        checkpoint=1,examples=len(data),placements=3,arms=3,stories=8192,cases=7).items()})


def train(p,out,k,cfg,x,r,val,verify):
    m=prior.reopen(p,'Split')
    assert base.state(m)==cfg['initial']
    path,log=out/(k+'.pt'),out/(k+'-updates.npy')
    if verify:
        info=load(out/'scores.json')['training'][k]
        assert digest(path)==info['weights'] and digest(log)==info['log']
        m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        assert base.validation(m,val)==info['checks'][str(info['steps'])]
        return m,info
    a=ref.task.Update(m,x[0],'Split')
    assert base.state(m)==cfg['initial']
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
    out.mkdir(exist_ok=True,parents=True)
    cfg,p,rates,valid,parts,packets,tests=inputs(root,mode=='preflight')
    setup=out/'setup.json'
    if mode=='preflight':
        qualify(cfg,p,rates,valid,parts,packets,tests)
        return write(setup,cfg)
    previous=load(setup)
    assert previous.pop('observations') and previous==cfg
    verify=mode=='verify'
    report=load(p[359]/'verified.json')
    raw,training,reads,hit,directions={},{},{},{},{}
    all_views={j:dict(Teacher={},Student={}) for j in parts}
    def save(k,a):raw[k]=store(out,k,a,verify)[0]
    for name,d in parts.items():save(name,d)
    for k in ('Split',*task.ARMS):
        if k=='Split':m=prior.reopen(p,k)
        else:
            x=base.gpu(packets[k].reshape(8192,32,129).astype('i8'))
            m,training[k]=train(p,out,k,cfg,x,rates,tests[0],verify)
            del x
        a,reads[k],_,_,d=ref.prev.measure(m,*tests[:-1])
        keep=tests[-1]
        d.update(ref.gate.assign(*ref.gate.margins(a['pred'],a['reverse'],a['other']),keep))
        directions[k]={j:ref.gate.interval(b,keep) for j,b in d.items()}
        save(k,dict(**a,keep=keep))
        views,arrays,hit[k]=chronicle(m,valid,parts,k,report)
        save(k+'-order',arrays)
        for name,v in views.items():
            for j,z in v.items():all_views[name][j].update(z)
        print(k,[round(v['Student'][k]['rates']['exact'],5) for v in views.values()],flush=True)
        del m
    rules={k:task.compare(all_views,hit,reads,k) for k in ('Blend','Far')}
    stopped=any(t['steps']<8192 for t in training.values())
    s=dict(setup=digest(setup),training=training,raw=raw,views=all_views,reads=reads,
           directions=directions,rules=rules,stopped=stopped,
           decision='negative' if stopped else rules['Blend']['decision'])
    if verify:assert s==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),s)
    print(s['decision'],rules)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
