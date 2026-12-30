"""F289. Separate learning to read live writes from keeping old messages readable."""
from pathlib import Path
import sys
import time

import numpy as np
import torch
import adapt_writer as aw
import bridge_probe as probe
import keep_reader as keep
import subword_adapt as base
import subword_bridge as fixed
import subword_open as reader
import synopsis_gallery as gallery
from subword_common import HERE,bind,digest,load,observations,vector,write
from subword_recursion import panel

SPEC = HERE.parent/'tasks/00277-subword-preserve.json'
MODULES = [*base.MODULES,'keep_reader','subword_preserve','test_subword_preserve','audit289']


def inputs(f257,f263,f276,f278,f281,f283,f284):
    meta = bind(f257,SPEC,MODULES)
    cfg,model,ids,prior = base.inputs(f257,f263,f276,f278,f281,f283)
    old = load(f284/'setup.json')
    assert old.pop('observations') and old==cfg
    live = load(f284/'verified.json')
    assert live==load(f284/'scores.json') and live['setup']==digest(f284/'setup.json')
    for k,h in live['raw'].items():
        assert digest(f284/(k+'.npz'))==h
    assert digest(f284/'Synopsis.pt')==live['training']['Synopsis']['weights']
    meta.update({k:v for k,v in cfg.items() if k not in ('code','spec_sha256')})
    meta.update(f284=digest(f284/'verified.json'),partition=probe.signature(keep.partition()))
    return meta,model,ids,prior,live


def preflight(meta,old,ids,live,f257,f263,f278,f284):
    # Replay the archived writer and all four reader-packet combinations.
    unprotected = aw.Writer(f263).cuda()
    unprotected.load_state_dict(torch.load(f284/'Synopsis.pt',map_location='cpu',weights_only=True))
    data,rates = base.records(old,unprotected.tree,panel(f257,'report'))
    assert rates==live['recall']['Synopsis']
    assert reader.store(f284,'Synopsis-report',data,True)==live['raw']['Synopsis-report']
    for split in probe.SPLITS:
        labels = gallery.load_labels(f278,split)
        for name in ('Synopsis','Shift'):
            with np.load(f284/f'{name}-{split}.npz') as f:
                assert gallery.evaluate(f['sim'],labels)==live['views'][split][name]['key']
    order,index = probe.schedule(),keep.partition()
    assert all(np.array_equal(np.sort(batch),np.arange(16,1040)) for batch in order.reshape(8,-1))
    assert np.array_equal(index[::1024].flatten(),np.arange(256))
    pair = tuple(torch.tensor(ids[k][order[0]],device='cuda',dtype=torch.long)
                 for k in ('Passage','Synopsis'))
    select = torch.tensor(index[0],device='cuda')
    m = aw.Writer(f263).cuda()
    assert fixed.state(m.tree)==fixed.state(old) and fixed.state(m.key)==meta['initial']
    match,now,before = keep.losses(m,old,pair,select)
    for x,y in zip(now,before,strict=True):
        torch.testing.assert_close(x,y,rtol=0,atol=0)
        assert x.isfinite() and x>0
    for arm in (now,before):
        m.zero_grad(set_to_none=True)
        torch.stack(arm).mean().backward()
        assert all(p.grad is None for p in m.key.parameters())
        assert all(p.grad is None for p in old.parameters())
        assert m.tree.levels.grad.norm(dim=1).min()>0
    rates = torch.tensor([aw.rates()[0],.001],device='cuda')
    ref = aw.Writer(f263).cuda()
    step = aw.Step(ref,pair)
    value = step(pair,rates)
    with np.load(f284/'Synopsis-updates.npz') as a:
        np.testing.assert_allclose(value.cpu().numpy(),a['stats'][0],rtol=1e-5,atol=1e-6)
    torch.testing.assert_close(value[0],match,rtol=1e-6,atol=1e-6)
    for policy in keep.ARMS:
        for active in (False,True):
            m = aw.Writer(f263).cuda()
            u = keep.Update(m,(*pair,select),old if policy=='Both' else None)
            assert all(not x.any() for o in u.opts for s in o.state.values() for x in s.values())
            z = u((*pair,select),rates if active else torch.zeros_like(rates))
            assert torch.isfinite(z).all() and z.min()>0
            torch.testing.assert_close(z[1],value[0],rtol=1e-6,atol=1e-6)
            torch.testing.assert_close(z[0],z[1]+4*z[4:].mean())
            assert (fixed.state(m.tree)!=fixed.state(old))==active
            if active:
                torch.testing.assert_close(vector(m.key),vector(ref.key),rtol=0,atol=1e-6)
            else:
                assert fixed.state(m.key)==meta['initial']
            del u,m
    assert fixed.fit.frozen_hash(old)==meta['frozen']
    counts = dict(sources=6,archive=2048,rows=8192,baseline=2,equal=2,first=2,
                  gradients=2,updates=4,frozen=1)
    meta['observations'] = observations(SPEC,{k:(0,v) for k,v in counts.items()})


def examine(model,ids,val,archive):
    row = base.acquire(model,ids,val)
    read = reader.receive(model.tree,archive,16,3)[1]
    row['old'] = reader.fidelity(read,val)
    return row


def train(out,name,f263,ids,device,val,archive,old,verify):
    path = out/(name+'.pt')
    order,index = probe.schedule(),keep.partition()
    model = aw.Writer(f263).cuda()
    columns = 8 if name=='Both' else 6
    if verify:
        training = load(out/'scores.json')['training'][name]
        assert digest(path)==training['weights']
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        assert examine(model,ids,val,archive)==training['history']['8192']
        with np.load(out/(name+'-updates.npz')) as log:
            for k,x in dict(order=order,rows=index,rates=aw.rates()).items():
                np.testing.assert_array_equal(log[k],x)
            assert log['stats'].shape==(len(order),columns) and np.isfinite(log['stats']).all()
        return model,training,digest(out/(name+'-updates.npz'))
    start = time.monotonic()
    choose = torch.tensor(index,device='cuda')
    def batch(i):
        return (*fixed.batch(device,'Synopsis',order[i]),choose[i])
    update = keep.Update(model,batch(0),old if name=='Both' else None)
    rates = torch.tensor(np.column_stack([aw.rates(),np.full(aw.STEPS,.001,dtype='f4')]),device='cuda')
    history = {}
    log = torch.empty((len(order),columns),device='cuda')
    for i in range(len(order)+1):
        if i:
            log[i-1] = update(batch(i-1),rates[i-1])
        if i in probe.CHECKS or i%512==0:
            assert torch.isfinite(log[:i]).all()
            print(name,i,round(time.monotonic()-start,1),log[i-1].tolist() if i else [])
        if i in probe.CHECKS:
            row = history[str(i)] = examine(model,ids,val,archive)
            print('held',i,row['held']['Synopsis']['estimate'],row['accuracy'],row['old'])
    assert (log[0,1:]>0).all() and (log[-1,1:]>0).all()
    torch.save(model.state_dict(),path)
    raw = dict(order=order,rows=index,rates=aw.rates(),stats=log.cpu().numpy())
    h = reader.store(out,name+'-updates',raw,False)
    record = dict(history=history,steps=len(order),weights=digest(path),seconds=time.monotonic()-start)
    return model,record,h


def decision(view,recall,paired):
    z = view['key']['two']
    search = (z['estimate']>=.6 and min(z['forward'],z['backward'])>.5 and
              paired['unprotected']['two']['ci95'][0]>-.05 and
              not any(x['collapsed'] for x in view['spread'].values()))
    retention = all(recall[k]['token']>=max(.95,recall['donor_'+k]['token']+.30) for k in ('on','nn'))
    return dict(search=search,retention=retention,decision='success' if search and retention else 'negative')


def main(mode,out,f257,f263,f276,f278,f281,f283,f284):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    meta,old,ids,prior,live = inputs(f257,f263,f276,f278,f281,f283,f284)
    if mode=='preflight':
        out.mkdir(parents=True,exist_ok=True)
        preflight(meta,old,ids,live,f257,f263,f278,f284)
        return write(out/'setup.json',meta)
    setup = load(out/'setup.json')
    assert setup.pop('observations') and setup==meta
    verify = mode=='verify'
    raw,training,recall,positions = {},{},{},{}
    views,roots,paired = ({s:{} for s in probe.SPLITS} for _ in range(3))
    val,report = (panel(f257,k) for k in ('validation','report'))
    archive = base.detail(old,val)[0]
    device = {} if verify else base.gpu(ids)
    for name in keep.ARMS:
        model,training[name],raw[name+'-updates'] = train(out,name,f263,ids,device,val,archive,old,verify)
        assert all(torch.equal(getattr(old,k),getattr(model.tree,k)) for k in ('positions','queries'))
        rec,recall[name] = base.records(old,model.tree,report)
        positions[name] = {k:(rec[k]==report).mean(0).tolist() for k in recall[name]}
        raw[name+'-report'] = reader.store(out,name+'-report',rec,verify)
        base.test_gallery(model,name,out,f257,f278,verify,raw,views,roots)
        del model
    assert fixed.fit.frozen_hash(old)==meta['frozen']
    for split in probe.SPLITS:
        table = views[split]
        for name,r in table.items():
            baselines = dict(fixed=prior['views'][split]['Synopsis']['key'],
                             unprotected=live['views'][split]['Synopsis']['key'],
                             Shift=live['views'][split]['Shift']['key'],
                             original=prior['references'][split]['Mean']['Root'],
                             hidden=prior['references'][split]['Dense']['Hidden'],
                             trigram=prior['lexical'][split]['trigram'],root=roots[split][name],
                             **{k:v['key'] for k,v in table.items() if k!=name})
            paired[split][name] = {k:gallery.paired(r['key'],s) for k,s in baselines.items()}
    verdicts = {n:decision(views['hard'][n],recall[n],paired['hard'][n]) for n in keep.ARMS}
    result = dict(setup=digest(out/'setup.json'),training=training,raw=raw,views=views,roots=roots,
                  recall=recall,positions=positions,paired=paired,verdicts=verdicts,
                  decision=verdicts['Both']['decision'])
    print(verdicts)
    if verify:
        assert result==load(out/'scores.json')
        write(out/'verified.json',result)
    else:
        write(out/'scores.json',result)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==10
    main(sys.argv[1],*map(Path,sys.argv[2:]))
