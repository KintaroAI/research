"""F284. Can the same tree learn better search geometry and still read its older roots?"""
from pathlib import Path
import sys
import time
import numpy as np
import torch

import adapt_writer as aw
import bridge_probe as probe
import subword_bridge as fixed
import subword_contrast as loss
import subword_open as reader
import synopsis_gallery as gallery
from subword_codec import restore
from subword_common import HERE,bind,digest,load,observations,vector,write
from subword_recursion import panel

SPEC = HERE.parent/'tasks/00272-subword-adapt.json'
MODULES = [*fixed.MODULES,'subword_adapt','adapt_writer','test_subword_adapt','audit284']
FITS = probe.FITS


def inputs(f257,f263,f276,f278,f281,f283):
    meta = bind(f257,SPEC,MODULES)
    cfg,model,ids = fixed.inputs(f257,f263,f276,f278,f281)
    original = load(f283/'setup.json')
    assert original.pop('observations') and cfg==original
    prior = load(f283/'verified.json')
    assert prior==load(f283/'scores.json') and prior['setup']==digest(f283/'setup.json')
    for k,v in prior['raw'].items():
        assert digest(f283/(k+'.npz'))==v
    record = prior['training']
    assert record['raw']==digest(f283/'updates.npz')
    assert np.array_equal(np.load(f283/'updates.npz')['order'],probe.schedule())
    assert record['weights']['8192']==digest(f283/'maps-8192.pt')
    assert digest(f263/'Mean.npz')==load(f263/'verified.json')['updates']['Mean']['raw']
    meta.update({k:cfg[k] for k in ['f263','f276','f278','f281','order','initial','frozen']})
    meta.update(f283=digest(f283/'verified.json'),rates=probe.signature(aw.rates()))
    return meta,model,ids,prior


def gpu(ids):
    return {k:torch.as_tensor(v,dtype=torch.long,device='cuda') for k,v in ids.items()}


def detail(model,rows):
    packet,_ = reader.send(model,rows,16)
    return packet,reader.receive(model,packet,16,3)[1]


def records(original,changed,ids):
    old,oo = detail(original,ids)
    new,nn = detail(changed,ids)
    def run(m,w):
        return reader.receive(m,w,16,3)[1]
    data = dict(ids=ids.astype('<u2'),old=old,new=new,oo=oo,nn=nn,
                on=run(changed,old),no=run(original,new),
                donor_on=run(changed,np.roll(old,len(old)//2,0)),
                donor_nn=run(changed,np.roll(new,len(new)//2,0)))
    policies = ('oo','on','no','nn','donor_on','donor_nn')
    for k in ('on','nn'):
        np.testing.assert_array_equal(data['donor_'+k],np.roll(data[k],len(old)//2,0))
    return data,{k:reader.fidelity(data[k],ids) for k in policies}


def baselines(f283,prior):
    state = torch.load(f283/'maps-8192.pt',map_location='cpu',weights_only=True)
    for name in FITS:
        head = fixed.fresh()
        head.load_state_dict(state[name])
        for split in ('val',*probe.SPLITS):
            raw = np.load(f283/f'Raw-{split}.npz')
            archive = np.load(f283/f'{name}-{split}.npz')
            for k in ('qwire','pwire'):
                np.testing.assert_array_equal(fixed.fit.key_wire(head,raw[k]),archive[k])
            if split=='val':
                cal = {k:probe.vectors(archive[k+'wire']) for k in 'qp'}
            else:
                sim = probe.similarities(probe.vectors(archive['qwire']),probe.vectors(archive['pwire']),cal)
                np.testing.assert_allclose(sim,archive['sim'],atol=1e-12,rtol=0)
                assert prior['views'][split][name]['key']['four']['groups']==len(sim)


def preflight(meta,old,ids,prior,f257,f263,f278,f283):
    baselines(f283,prior)
    for name in FITS:
        k = np.load(f283/f'{name}-hard.npz')['sim']
        assert gallery.evaluate(k,gallery.load_labels(f278,'hard'))==prior['views']['hard'][name]['key']
    ids64 = panel(f257,'report')
    ref = np.load(f263/'Mean.npz')
    packet,pp = detail(old,ids64)
    np.testing.assert_array_equal(ids64,ref['ids'])
    np.testing.assert_array_equal(packet,ref['wire3'])
    np.testing.assert_array_equal(pp,ref['pred'][3,0])
    reader.oracle()
    loss.analytic('cuda')
    first = int(probe.schedule()[0])
    pair = [torch.tensor(ids[k][first],device='cuda',dtype=torch.long) for k in ('Passage','Synopsis')]
    live = aw.Writer(f263).cuda()
    assert fixed.state(live.key)==meta['initial'] and fixed.state(live.tree)==fixed.state(old)
    wires = [reader.send(old,x.cpu().numpy(),16)[0] for x in pair]
    paths = [live.path(x) for x in pair]
    for x,wire,path in zip(pair,wires,paths,strict=True):
        np.testing.assert_array_equal(aw.to_numpy(path[-1]),wire)
        test = x.clone()
        test[1:] = 0
        np.testing.assert_array_equal(aw.to_numpy(live.path(test)[-1])[:1],wire[:1])
        for y in path:
            y.retain_grad()
    z = loss.contrast(*(live.key(path[-1]) for path in paths))
    z.backward()
    assert all(y.grad is not None and torch.isfinite(y.grad).all() and y.grad.norm()>0
               for path in paths for y in path)
    assert live.tree.levels.grad.norm(dim=1).min()>0
    refhead = fixed.fresh()
    opt = torch.optim.AdamW(refhead.parameters(),lr=.001)
    loss.step(refhead,opt,*(restore(w,'cuda') for w in wires))
    # Fresh graph objects after the eager gradient checks.
    for active in (False,True):
        m = aw.Writer(f263).cuda()
        update = aw.Step(m,pair)
        assert fixed.state(m.key)==meta['initial'] and fixed.state(m.tree)==fixed.state(old)
        assert all(not v.any() for o in update.opts for s in o.state.values() for v in s.values())
        rate = [float(aw.rates()[0]),.001] if active else [0.,0.]
        stats = update(pair,torch.tensor(rate,device='cuda'))
        assert torch.isfinite(stats).all() and stats.min()>0
        assert (fixed.state(m.tree)!=fixed.state(old))==active
        assert (fixed.state(m.key)!=meta['initial'])==active
        if active:
            torch.testing.assert_close(vector(m.key),vector(refhead),rtol=0,atol=1.e-6)
        del update,m
    for x,w,d in zip(pair,wires,[3,1],strict=True):
        x.zero_()
        assert reader.receive(live.tree,w,16,d)[1].shape==(256,8<<d)
    counts = dict(sources=5,archive=2048,tasks=3,labels=3,independent=2,writers=2,
                  gradients=3,updates=3,match=1)
    meta['observations'] = observations(SPEC,{k:(0,v) for k,v in counts.items()})


def acquire(model,ids,val):
    train_views = {}
    for k in probe.FIELDS:
        rows = ids[k][:probe.RESERVED].reshape(-1,ids[k].shape[-1])
        train_views[k] = reader.send(model.tree,rows,16)[0]
    keys = fixed.projects(model.key,train_views)
    score = fixed.diagnostic(keys)
    _,decoded = detail(model.tree,val)
    return dict(held=score,accuracy=reader.fidelity(decoded,val),
                hashes={k:probe.signature(w) for k,w in keys.items()})


def train(out,name,f263,ids,device,val,verify):
    path = out/(name+'.pt')
    batch = lambda i:fixed.batch(device,name,i)
    order = probe.schedule()
    model = aw.Writer(f263).cuda()
    if verify:
        training = load(out/'scores.json')['training'][name]
        assert digest(path)==training['weights']
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        assert acquire(model,ids,val)==training['history']['8192']
        with np.load(out/(name+'-updates.npz')) as log:
            np.testing.assert_array_equal(log['order'],order)
            np.testing.assert_array_equal(log['rates'],aw.rates())
            assert log['stats'].shape==(len(order),3) and np.isfinite(log['stats']).all()
        return model,training,digest(out/(name+'-updates.npz'))
    start = time.monotonic()
    update = aw.Step(model,batch(order[0]))
    rates = torch.tensor(np.column_stack([aw.rates(),np.full(aw.STEPS,.001,dtype='f4')]),device='cuda')
    history = {}
    log = torch.empty((len(order),3),device='cuda')
    for i in range(len(order)+1):
        if i:
            log[i-1] = update(batch(order[i-1]),rates[i-1])
        if i in probe.CHECKS or i%512==0:
            assert torch.isfinite(log[:i]).all()
            print(name,i,round(time.monotonic()-start,1),log[i-1].tolist() if i else [])
        if i in probe.CHECKS:
            row = history[str(i)] = acquire(model,ids,val)
            print('held',i,[row['held'][k]['estimate'] for k in ('Next','Synopsis')],row['accuracy'])
    assert (log[0,1:]>0).all() and (log[-1,1:]>0).all()
    torch.save(model.state_dict(),path)
    h = reader.store(out,name+'-updates',dict(order=order,rates=aw.rates(),stats=log.cpu().numpy()),False)
    record = dict(history=history,steps=len(order),weights=digest(path),seconds=time.monotonic()-start)
    return model,record,h


def test_gallery(model,name,out,f257,f278,verify,raw,views,roots):
    for split in ('val',*probe.SPLITS):
        if split=='val':
            p = panel(f257,'validation')
            q = p.reshape(-1,16)
        else:
            q,p = gallery.load_fields(f278,split)
        data = reader.extract('Mean',model.tree,q,p)
        rq,rp = data['qwire'],data['pwire']
        read = dict(query=data['qp'],passage=data['pp'])
        wire = fixed.projects(model.key,dict(qwire=rq,pwire=rp))
        payload = dict(**wire,qroot=rq,proot=rp,qp=read['query'],pp=read['passage'])
        if split=='val':
            base = {k:probe.vectors(wire[k+'wire']) for k in 'qp'}
            cal = dict(q=probe.vectors(rq),p=probe.vectors(rp))
        else:
            labels = gallery.load_labels(f278,split)
            r,arrays = probe.search(probe.vectors(wire['qwire']),probe.vectors(wire['pwire']),
                                    base,labels,dict(query=q,passage=p),read)
            s = probe.similarities(probe.vectors(rq),probe.vectors(rp),cal)
            payload.update(**arrays,root=s)
            views[split][name] = r
            roots[split][name] = gallery.evaluate(s,labels)
            print(split,name,r['key'].get('two',r['key']['four'])['estimate'])
        tag = name+'-'+split
        raw[tag] = reader.store(out,tag,payload,verify)


def decision(views,recall,paired):
    name = 'Synopsis'
    z = views[name]['key']['two']
    search = (z['estimate']>.6 and min(z['forward'],z['backward'])>.5 and
              all(paired[name][k]['two']['ci95'][0]>0 for k in ('fixed','Shift','trigram')) and
              not any(x['collapsed'] for x in views[name]['spread'].values()))
    m = recall[name]
    retention = all(m[k]['token']>=max(.95,m['donor_'+k]['token']+.30) for k in ('on','nn'))
    return dict(search=search,retention=retention,decision='success' if search and retention else 'negative')


def main(mode,out,f257,f263,f276,f278,f281,f283):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    meta,old,ids,prior = inputs(f257,f263,f276,f278,f281,f283)
    if mode=='preflight':
        out.mkdir(parents=True,exist_ok=True)
        preflight(meta,old,ids,prior,f257,f263,f278,f283)
        return write(out/'setup.json',meta)
    setup = load(out/'setup.json')
    assert setup.pop('observations') and setup==meta
    verify = mode=='verify'
    raw,training,recall,positions = {},{},{},{}
    views,roots,paired = ({s:{} for s in probe.SPLITS} for _ in range(3))
    val,report = (panel(f257,k) for k in ('validation','report'))
    device = {} if verify else gpu(ids)
    for name in FITS:
        model,training[name],raw[name+'-updates'] = train(out,name,f263,ids,device,val,verify)
        assert all(torch.equal(getattr(old,k),getattr(model.tree,k)) for k in ('positions','queries'))
        rec,recall[name] = records(old,model.tree,report)
        positions[name] = {k:(rec[k]==report).mean(0).tolist() for k in recall[name]}
        raw[name+'-report'] = reader.store(out,name+'-report',rec,verify)
        test_gallery(model,name,out,f257,f278,verify,raw,views,roots)
        del model
    assert fixed.fit.frozen_hash(old)==meta['frozen']
    for split in probe.SPLITS:
        table = views[split]
        for name,r in table.items():
            baselines = dict(fixed=prior['views'][split][name]['key'],
                             original=prior['references'][split]['Mean']['Root'],
                             hidden=prior['references'][split]['Dense']['Hidden'],
                             trigram=prior['lexical'][split]['trigram'],root=roots[split][name],
                             **{k:v['key'] for k,v in table.items() if k!=name})
            paired[split][name] = {k:gallery.paired(r['key'],s) for k,s in baselines.items()}
    result = dict(setup=digest(out/'setup.json'),training=training,raw=raw,views=views,roots=roots,
                  recall=recall,positions=positions,paired=paired,
                  **decision(views['hard'],recall,paired['hard']))
    print(result['decision'],result['search'],result['retention'])
    if verify:
        assert result==load(out/'scores.json')
        write(out/'verified.json',result)
    else:
        write(out/'scores.json',result)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==9
    main(sys.argv[1],*map(Path,sys.argv[2:]))
