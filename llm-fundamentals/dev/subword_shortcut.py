"""F361. Train and check a lightweight 128-coordinate projection on frozen parent packets."""
from pathlib import Path
import copy
import sys
import time

import numpy as np
import torch
from subword_common import HERE,Step,bind,cosine,digest,fingerprint,load,observations,stream,write
from subword_countwords import store
import subword_sibling as base
import subword_carriage as prev
import shortcut_probe as test

SPEC=HERE.parent/'tasks/00349-subword-shortcut.json'
MODULES=prev.MODULES+['shortcut_probe','subword_shortcut','test_subword_shortcut','audit361']


def inputs(root):
    prior,p,_,edits,positions,_=prev.inputs(root)
    cfg=bind(p[257],SPEC,MODULES)
    for n,name in ((356,'carriage'),(348,'gap')):
        q=p[n]=root/f'exp_{n:05d}'/('001_'+name)
        c=load(q/'setup.json')
        s=load(q/'verified.json')
        assert s==load(q/'scores.json') and s['setup']==digest(q/'setup.json')
        assert c.pop('observations') and c['f257']==cfg['f257']
        cfg['f'+str(n)]=digest(q/'verified.json')
        if n==356:
            assert c==prior
            for k,h in s['raw'].items():assert digest(q/(k+'.npz'))==h
        else:
            assert digest(q/'source.json')==c['source']
            assert digest(q/'panel.npz')==load(q/'source.json')['panels']['source']
    with np.load(p[348]/'panel.npz') as z:
        ix=z['arrival'].ravel()
        np.testing.assert_array_equal(np.sort(ix),np.arange(8704))
        panel=z['windows'][ix[512:],:64].copy()
    train=stream(p[257],'train')
    pos,steps=test.schedule(len(train))
    examples=train[pos[:,None]+np.arange(64)]
    valid=stream(p[257],'validation')[:65536].reshape(1024,64).copy()
    cfg.update(panel=fingerprint(panel),valid=fingerprint(valid),training=fingerprint(examples),
               schedule=fingerprint(steps),offsets=fingerprint(pos),terms=prior['terms'])
    m=prev.prev.reopen(p,'Paired').requires_grad_(False)
    cfg['frozen']=base.state(m)
    cfg['head']=sum(v.numel() for v in m.key.parameters())
    return cfg,p,m,examples,valid,steps,panel,(edits,positions)


@torch.no_grad()
def collect(m,x):
    wire,clean=base.reader.send(m.tree,x,16)
    child=prev.openwire(m,wire,64)[0]
    def pool(w):
        return prev.project(m,w).reshape(-1,4,128).mean(1,dtype='f8')
    return dict(wire=wire,raw=base.values(wire).astype('<f2'),Direct=prev.project(m,wire),
                Reopen=pool(child),Original=pool(clean))


def pair(record):
    a=np.concatenate([record['raw'].astype('f4'),record['Reopen'].astype('f4')],1)
    return base.gpu(a)


def new(m,batch,k):
    head=copy.deepcopy(m.key).requires_grad_(True)
    step=Step(head,batch,lambda h,b:test.loss(h,b,k))
    assert base.state(head)==base.state(m.key)
    return head,step


def qualify(cfg,p,m,examples,edits):
    test.controls()
    batch=pair(collect(m,examples[:256]))
    for k in test.ARMS:
        head,step=new(m,batch,k)
        ref=test.loss(head,batch,k)[0].detach()
        score=step(batch,base.gpu(.001))
        assert abs(score[0].item()-ref.item())<.002 and score[1]>0
        assert all(v.grad is not None for v in head.parameters())
        assert all(v.grad is None for v in m.parameters()) and base.state(head)!=base.state(m.key)
    x=edits
    q=collect(m,x)
    _,read=prev.openwire(m,q['wire'],64)
    with np.load(p[356]/'Paired-64.npz') as a:np.testing.assert_array_equal(read,a['read'])
    for name in ('Direct','Reopen'):
        vec=prev.task.groups(q[name])
        with np.load(p[356]/('Paired-64-'+name+'.npz')) as a:np.testing.assert_array_equal(vec,a['data'])
    assert base.state(m)==cfg['frozen']
    cfg['observations']=observations(SPEC,{k:(0,v) for k,v in dict(
         records=len(examples),panel=8192,source=len(x),gradients=2,cases=4,places=4).items()})


@torch.no_grad()
def projection(head,z):
    return head(base.gpu(z['raw'].astype('f4'))).half().cpu().numpy()


@torch.no_grad()
def alignment(x,y):
    return float((test.unit(x)*test.unit(y)).sum(1).mean())


def fit(out,k,m,training,valid,index,verify):
    path=out/(k+'.pt')
    log=out/(k+'-log.npy')
    if verify:
        row=load(out/'scores.json')['training'][k]
        assert row['weights']==digest(path) and row['log']==digest(log)
        head=copy.deepcopy(m.key)
        head.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
        assert alignment(projection(head,valid),valid['Reopen'])==row['checks'][str(row['steps'])]
        return head,row
    idx=base.gpu(index)
    head,step=new(m,training[idx[0]],k)
    lr=base.gpu(cosine(len(index),128,.001))
    checks=dict(direct=alignment(valid['Direct'],valid['Reopen']))
    costs=torch.empty((len(index),2),device='cuda')
    start=time.monotonic()
    for j in range(len(index)):
        costs[j].copy_(step(training[idx[j]],lr[j]))
        n=j+1
        if n in (256,512,1024,2048,4096):
            assert torch.isfinite(costs[:n]).all()
            checks[str(n)]=alignment(projection(head,valid),valid['Reopen'])
            print(k,n,'alignment',checks[str(n)],flush=True)
            if k=='Shortcut' and n==2048 and test.stop(checks):break
    elapsed=time.monotonic()-start
    torch.save(head.state_dict(),path)
    np.save(log,costs[:n].cpu().numpy())
    return head,dict(weights=digest(path),log=digest(log),seconds=elapsed,steps=n,checks=checks)


@torch.no_grad()
def costs(m,head,wire):
    # The child-only path does not have to compute text probabilities.
    from torch.nn.attention import sdpa_kernel,SDPBackend
    def pooled():
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
            a=m.tree.expand(m.tree.expand(x.view(-1,2,256),3),2)
        return m.key(a.reshape(-1,512)).half().view(-1,4,128).double().mean(1)
    x=base.gpu(base.values(wire[:1024]))
    actions=dict(Direct=lambda:m.key(x).half(),Shortcut=lambda:head(x).half(),Reopen=pooled)
    for f in actions.values():f()
    times={k:[] for k in actions}
    for j in range(10):
        for k in np.roll(list(actions),j):
            torch.cuda.synchronize()
            start=time.perf_counter()
            actions[k]()
            torch.cuda.synchronize()
            times[k].append(time.perf_counter()-start)
    return dict(batch=len(x),seconds=times)


def main(mode,out,root):
    out.mkdir(exist_ok=True,parents=True)
    cfg,p,m,train,val,index,panel,(edits,_)=inputs(root)
    setup=out/'setup.json'
    if mode=='preflight':
        qualify(cfg,p,m,train,edits)
        return write(setup,cfg)
    earlier=load(setup)
    assert earlier.pop('observations') and earlier==cfg
    verify=mode=='verify'
    raw,training,group,hits,top={}, {}, {}, {}, {}
    def record(k,a):raw[k]=store(out,k,a,verify)[0]
    valid=collect(m,val)
    records=None if verify else pair(collect(m,train))
    print('Training examples ready',flush=True)
    heads={}
    for k in test.ARMS:
        heads[k],training[k]=fit(out,k,m,records,valid,index,verify)
        assert base.state(m)==cfg['frozen']
    stories,changes=collect(m,panel),collect(m,edits)
    for k,h in heads.items():
        stories[k]=projection(h,stories)
        changes[k]=projection(h,changes)
    query=prev.prev.send(m,panel.reshape(-1,16))[1]
    record('query',dict(query=query))
    order,y=prev.task.prev.design()
    names=('Direct','Reopen','Original',*test.ARMS)
    for k in names:
        keys=stories[k]
        ids,ties=test.search(query,keys)
        hits[k],top[k]=test.summarize(ids,ties)
        record(k,dict(ids=ids,ties=ties,keys=keys))
        group[k],values=prev.task.prev.tree.view(prev.task.groups(changes[k]),order,y)
        record(k+'-tree',values)
        print(k,hits[k],group[k]['purity'],group[k]['hit'],flush=True)
    result=test.judge(top,group)
    if training['Shortcut']['steps']!=4096:result.update(decision='negative',stopped=True)
    if not verify:write(out/'timings.json',costs(m,heads['Shortcut'],stories['wire']))
    assert base.state(m)==cfg['frozen']
    s=dict(setup=digest(setup),training=training,raw=raw,group=group,hits=hits,**result)
    if verify:assert s==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),s)
    print(result)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
