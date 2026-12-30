"""F299. Learn only from a training token stream and an earlier text reader."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

import adjacent_probe as probes
import adapt_writer as aw
import keep_reader as keep
import subword_adapt as base
import subword_neighbors as neighbors
import subword_open as reader
from subword_bridge import fit,state
from subword_common import bind,digest,load,observations,vector,write,stream,fingerprint
from subword_recursion import panel

MODULES = [*neighbors.MODULES,'keep_reader','adjacent_probe','subword_adjacent',
           'test_subword_adjacent','audit299']


def setup(f257,f263,f278,f290):
    meta = bind(f257,probes.SPEC,MODULES)
    assert '3090' in meta['device']
    for k,path in [('f263',f263),('f278',f278),('f290',f290)]:
        s = load(path/'verified.json')
        assert s==load(path/'scores.json') and s['setup']==digest(path/'setup.json')
        assert load(path/'setup.json')['f257']==meta['f257']
        meta[k] = digest(path/'verified.json')
        if k=='f263':
            for file,tag in [('Mean.pt','weights'),('Mean.npz','raw')]:
                assert digest(path/file)==s['updates']['Mean'][tag]
        if k=='f278':
            for file in ('inputs.npz','labels.npz'):
                assert digest(path/file)==s['raw'][file]
        if k=='f290':
            for tag in ('panel','detail','Synopsis'):
                assert digest(path/(tag+'.npz'))==s['raw'][tag]
    offsets,rows = probes.draw(stream(f257,'train'))
    old = reader.reader('Mean',None,f263,None).requires_grad_(False)
    meta.update(offsets=fingerprint(offsets),stream=fingerprint(rows),frozen=fit.frozen_hash(old))
    return meta,offsets,rows,old,s


def pair(arm,x):
    p,q = x[:,:64].contiguous(),x[:,64:].contiguous()
    return p,(q.roll(1,0) if arm=='Rotate' else q)


def control(arm,x,old,f263,active):
    m = aw.Writer(f263).cuda()
    assert state(m.tree)==state(old)
    batch = pair(arm,x)
    if arm=='Protected':
        batch += (torch.arange(32,device='cuda'),)
        step = keep.Update(m,batch,old)
    else:
        step = aw.Step(m,batch)
    assert all(not v.any() for o in step.opts for s in o.state.values() for v in s.values())
    initial = vector(m.key)
    rate = torch.tensor([aw.rates()[0],.001],device='cuda')
    value = step(batch,rate if active else torch.zeros_like(rate))
    assert torch.isfinite(value).all() and value.min()>0
    assert (state(m.tree)!=state(old))==active
    assert (not torch.equal(initial,vector(m.key)))==active
    grad = torch.cat([p.grad.detach().flatten() for p in m.key.parameters()])
    return value[1 if arm=='Protected' else 0].clone(),vector(m.key),grad


def preflight(meta,rows,old,s,f257,f263,f290,data,text):
    from test_subword_adjacent import ranking
    ranking()
    assert rows.shape==(1024,256,80)
    assert (rows[:,:,64:]!=np.roll(rows[:,:,64:],1,axis=1)).any(2).all()
    with np.load(f290/'Synopsis.npz') as r:
        a,_ = probes.animals(r['wire'],r['center'],data,text)
        assert a==s['views']['Synopsis']
    ids = panel(f257,'report')
    packet,restored = base.detail(old,ids)
    with np.load(f263/'Mean.npz') as prior:
        assert np.mean(prior['pred'][3,0]==restored)>=.99
    donor = np.roll(packet,1024,axis=0)
    np.testing.assert_array_equal(reader.receive(old,donor,16,3)[1],np.roll(restored,1024,0))
    x = torch.tensor(rows[probes.order()[0]],device='cuda',dtype=torch.long)
    for active in (False,True):
        a,_,b = [control(arm,x,old,f263,active) for arm in probes.ARMS]
        for left,right in zip(a,b,strict=True):
            torch.testing.assert_close(left,right,rtol=1e-5,atol=1e-6)
    assert fit.frozen_hash(old)==meta['frozen']
    counts = dict(sources=4,batches=1024,baseline=2048,panel=42,rotate=1024,paired=3,
                  first=2,optimizer=6,reader=2)
    meta.update(observations=observations(probes.SPEC,{k:(0,n) for k,n in counts.items()}))


def examine(model,val,archive):
    _,pred = base.detail(model.tree,val)
    old = reader.receive(model.tree,archive,16,3)[1]
    return dict(live=reader.fidelity(pred,val),archive=reader.fidelity(old,val))


def train(out,name,f263,device,val,archive,old,verify):
    path = out/(name+'.pt')
    order,index = probes.order(),keep.partition()
    m = aw.Writer(f263).cuda()
    protected = name=='Protected'
    columns = 8 if protected else 3
    if verify:
        record = load(out/'scores.json')['training'][name]
        assert digest(path)==record['weights']
        m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        assert examine(m,val,archive)==record['history']['8192']
        with np.load(out/(name+'-updates.npz')) as log:
            for k,v in dict(order=order,index=index,rates=aw.rates()).items():
                np.testing.assert_array_equal(log[k],v)
            assert log['stats'].shape==(len(order),columns) and np.isfinite(log['stats']).all()
        return m,record,digest(out/(name+'-updates.npz'))
    choose = torch.tensor(index,device='cuda')
    def batch(i):
        pq = pair(name,device[order[i]])
        return (*pq,choose[i]) if protected else pq
    start = time.monotonic()
    step = keep.Update(m,batch(0),old) if protected else aw.Step(m,batch(0))
    rates = torch.tensor(np.column_stack([aw.rates(),np.full(8192,.001,dtype='f4')]),device='cuda')
    log = torch.empty((8192,columns),device='cuda')
    history = {}
    for i in range(8193):
        if i:
            log[i-1] = step(batch(i-1),rates[i-1])
        if i in base.probe.CHECKS or i%512==0:
            assert torch.isfinite(log[:i]).all()
            print(name,i,round(time.monotonic()-start,1),log[i-1].tolist() if i else [])
        if i in base.probe.CHECKS:
            row = history[str(i)] = examine(m,val,archive)
            print(name,'held',i,row)
    assert (log[[0,-1]]>0).all()
    torch.save(m.state_dict(),path)
    raw = dict(order=order,index=index,rates=aw.rates(),stats=log.cpu().numpy())
    h = reader.store(out,name+'-updates',raw,False)
    record = dict(history=history,steps=8192,weights=digest(path),seconds=time.monotonic()-start)
    return m,record,h


def main(mode,out,f257,f263,f278,f290):
    assert mode in ('preflight','run','verify')
    meta,offsets,rows,old,s = setup(f257,f263,f278,f290)
    data = dict(np.load(f290/'panel.npz'))
    text = np.load(f290/'detail.npz')['decoded']
    if mode=='preflight':
        out.mkdir(exist_ok=True,parents=True)
        preflight(meta,rows,old,s,f257,f263,f290,data,text)
        return write(out/'setup.json',meta)
    cfg = load(out/'setup.json')
    assert cfg.pop('observations') and cfg==meta
    verify = mode=='verify'
    device = None if verify else torch.tensor(rows,device='cuda',dtype=torch.long)
    val,ids = (panel(f257,k) for k in ('validation','report'))
    archive = base.detail(old,val)[0]
    raw = dict(offsets=reader.store(out,'offsets',dict(starts=offsets),verify))
    training,recall = {},{}
    views = {k:s['views'][k] for k in ('Mean','Trigram','Next','Synopsis')}
    stories,roots = ({k:{} for k in ('hard','random')} for _ in range(2))
    for name in probes.ARMS:
        m,training[name],raw[name+'-updates'] = train(out,name,f263,device,val,archive,old,verify)
        assert all(torch.equal(getattr(old,k),getattr(m.tree,k)) for k in ('positions','queries'))
        rec,recall[name] = base.records(old,m.tree,ids)
        raw[name+'-report'] = reader.store(out,name+'-report',rec,verify)
        base.test_gallery(m,name,out,f257,f278,verify,raw,stories,roots)
        center = np.load(out/(name+'-val.npz'))['qwire'].view('<f2').astype(float).mean(0)
        wire = neighbors.rate.project(m,data['ids'].reshape(-1,16))[1]
        views[name],payload = probes.animals(wire,center,data,text)
        raw[name] = reader.store(out,name,payload,verify)
        print(name,views[name]['full']['intact']['estimate'],recall[name])
        del m
    assert fit.frozen_hash(old)==meta['frozen']
    result = dict(setup=digest(out/'setup.json'),training=training,raw=raw,views=views,roots=roots,
                  stories=stories,recall=recall,**probes.decision(views,recall))
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print(result['decision'],result['combined'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==7
    main(sys.argv[1],*map(Path,sys.argv[2:]))
