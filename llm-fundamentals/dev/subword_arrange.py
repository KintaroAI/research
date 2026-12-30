"""F379. Learn to sort isolated messages on training text only."""
from pathlib import Path
import sys
import time
import numpy as np
import torch
from subword_common import HERE,bind,digest,fingerprint,load,observations,stream,write
from subword_countwords import store
import subword_ordering as prior
import subword_sibling as base
import distance_probe
import arrange_head as task

SPEC=HERE.parent/'tasks/00367-subword-arrange.json'
MODULES=prior.MODULES+['audit359','subword_arrange','arrange_head','distance_probe',
                       'test_subword_arrange','audit379']


def inputs(root,check):
    c,p,valid,parts=prior.inputs(root)
    cfg=bind(p[257],SPEC,MODULES)
    q=p[359]=root/'exp_00359/001_ordering'
    prev=load(q/'setup.json')
    assert prev.pop('observations') and c==prev
    report=load(q/'verified.json')
    assert report==load(q/'scores.json') and report['setup']==digest(q/'setup.json')
    cfg['f359']=digest(q/'verified.json')
    for name,data in parts.items():
        for j in (name,name+'-Split'):assert digest(q/(j+'.npz'))==report['raw'][j]
        with np.load(q/(name+'.npz')) as z:
            for k,v in data.items():np.testing.assert_array_equal(z[k],v)
    with np.load(p[348]/'panel.npz') as z:
        w=z['windows'][z['arrival'].ravel()[512:]]
        for gap in (8,32):parts['Gap'+str(gap)]=distance_probe.other(w,gap)
    cfg['panels']={k:{j:fingerprint(v) for j,v in d.items()} for k,d in parts.items()}
    vocab=[bytes.fromhex(k) for k in load(p[257]/'pieces.json')]
    train=task.draw(stream(p[257],'train'),vocab,check)
    cfg['training']=[fingerprint(a) for a in train]
    cfg['rates']=fingerprint(task.schedule())
    cfg['initial']=base.state(task.make('cpu'))
    return cfg,p,valid,parts,train


def panels(cfg,p,writer,valid,parts):
    normalize=prior.packet(writer,valid)[0]
    ref=load(p[359]/'verified.json')
    panels={}
    report={}
    for k,data in parts.items():
        ids=data['ids']
        z,wire=prior.packet(writer,ids)
        edges=prior.scoring(z,normalize,'Split','x')['Full']
        full=base.reader.receive(writer.tree,wire,16,1)[1].reshape(ids.shape)
        if k in ref['results']:
            with np.load(p[359]/(k+'-Split.npz')) as f:
                np.testing.assert_array_equal(f['StudentSplit'],edges)
                np.testing.assert_array_equal(f['pieces'],full.reshape(-1,16))
        acc=float((full==ids).all(-1).mean())
        assert acc>=.99
        panels[k]=dict(**data,edges=edges,full=full,
                       x=wire.view('<f2').reshape(-1,4,512))
        report[k]=dict(readback=acc,wire=fingerprint(wire))
    cfg['control']=report
    return panels


def encode(model,ids):
    w=base.reader.send(model.tree,ids.reshape(-1,16),16)[0]
    return w.view('<f2').reshape(-1,4,512)


def qualify(cfg,writer,train):
    task.controls()
    _,ids,bad,_=train
    small=ids[:task.B]
    y=encode(writer,small)
    np.testing.assert_array_equal(encode(writer,small[::-1,::-1].copy()),y[::-1,::-1])
    h=base.gpu(y)
    ix=base.gpu(np.arange(task.B))
    for arm in task.ARMS:
        m=task.make('cuda')
        step=task.update(m,arm,h,base.gpu(bad[:task.B]),ix)
        assert base.state(m)==cfg['initial']
        loss=step(ix,base.gpu(.001)).clone()
        g=m.ff[-1].weight.grad
        assert torch.isfinite(loss).all() and g[:4].abs().sum()>0
        assert (g[4:].abs().sum()==0).item()==(arm=='Stage')
        assert base.state(m)!=cfg['initial']
        del m,step
    cfg['observations']=observations(SPEC,{k:(0,n) for k,n in dict(
        stories=len(ids),panels=5,replay=3,interventions=3,orders=24,decisions=3).items()})


def fit(out,k,table,bad,steps,cfg,verify):
    model=task.make('cuda')
    path=out/(k+'.pt')
    log=out/(k+'.npy')
    if verify:
        info=load(out/'scores.json')['training'][k]
        assert digest(path)==info['checkpoint'] and digest(log)==info['log']
        model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
        return model.eval(),info
    rates=base.gpu(task.schedule())
    step=task.update(model,k,table,bad,steps[0])
    assert base.state(model)==cfg['initial']
    losses=torch.empty((len(steps),3),device='cuda')
    torch.cuda.synchronize()
    start=time.monotonic()
    for j in range(len(steps)):
        losses[j].copy_(step(steps[j],rates[j]))
    losses=losses.cpu().numpy()
    seconds=time.monotonic()-start
    assert np.isfinite(losses).all()
    np.save(log,losses)
    torch.save(model.state_dict(),path)
    info=dict(seconds=seconds,checkpoint=digest(path),log=digest(log),steps=len(steps),
              by_epoch=losses.reshape(4,-1,3).mean(1,dtype='f8').tolist())
    print(k,info['by_epoch'],seconds,flush=True)
    return model.eval(),info


def main(mode,out,root):
    out.mkdir(exist_ok=True,parents=True)
    pre=mode=='preflight'
    cfg,p,valid,parts,train=inputs(root,pre)
    writer=prior.reopen(p,'Split')
    initial=base.state(writer)
    blocks=panels(cfg,p,writer,valid,parts)
    path=out/'setup.json'
    if pre:
        qualify(cfg,writer,train)
        assert base.state(writer)==initial
        return write(path,cfg)
    setup=load(path)
    assert setup.pop('observations') and setup==cfg
    verify=mode=='verify'
    starts,ids,bad,steps=train
    raw,training,views={}, {}, {}
    def save(name,d):raw[name]=store(out,name,d,verify)[0]
    save('inputs',dict(starts=starts,bad=bad,steps=steps))
    if not verify:
        wires=[encode(writer,ids[j:j+8192]) for j in range(0,len(ids),8192)]
        table=base.gpu(np.concatenate(wires))
        del wires
    else:table=None
    assert base.state(writer)==initial
    del writer
    models={}
    for k in task.ARMS:
        models[k],training[k]=fit(out,k,table,base.gpu(bad),base.gpu(steps),cfg,verify)
    for name,d in blocks.items():
        scores={}
        view=views[name]={}
        hit={}
        with torch.no_grad():
            for k,m in models.items():
                v=d['out'+k]=m.ff(base.gpu(d['x']).float()).cpu().numpy()
                scores.update(task.scores(v,k))
        for key,z in scores.items():
            view[key],hit[key]=task.mark(z,d['perm'])
            d['s'+key]=z
        ref,hit['Split']=task.order.score(d['edges'],d['perm'])
        view['Split']=ref['rates']
        if name=='Gap':decision,effects=task.decision(view,hit)
        save(name,d)
        print(name,{k:round(x['exact'],5) for k,x in view.items()},flush=True)
    report=dict(setup=digest(path),decision=decision,training=training,views=views,
                control=cfg['control'],effects=effects,raw=raw)
    if verify:assert report==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),report)
    print(decision,effects)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
