"""F370. Fit on disjoint stories before spending a single report reader pass."""
from pathlib import Path
import sys

import numpy as np
import torch

import audit370 as audit
import offset_model as model
import offset_panel as panel
import offset_probe as probe
import prekey_index as index
import rare_index
import storybank_index as tree
import storybank_probe as banks
import subword_longrecall as old
import subword_open as reader
import subword_prekeys as previous
import subword_retrieve as writer
from subword_common import bind,digest,load,observations,write,vector,fingerprint

SPEC = panel.SPEC
CODE = sorted(set(previous.CODE)|set(panel.code())|{'offset_model','offset_probe',
              'subword_offset','audit370','test_subword_offset'})
eq = np.testing.assert_array_equal
unpack = old.prior.unpack
clock = old.clock
ARMS = model.ARMS


def state(m):
    return fingerprint(vector(m).cpu().numpy())


def gpu(x):
    return torch.as_tensor(np.ascontiguousarray(x,dtype='i8'),device='cuda')


def inputs(out,data,cache):
    p = audit.source(out,data,cache)
    cfg = bind(p[257],SPEC,CODE)
    root,_,saved,lm,_,letters,_ = old.inputs(p[360],data,cache)
    assert all(load(p[360]/'setup.json')[k]==v for k,v in root.items())
    lm.eval().requires_grad_(False)
    packet = unpack(out/'panel.npz')
    features = model.rarity(packet['fit'][:,:64],letters)
    fresh = model.fresh(features)
    cfg.update(source=digest(out/'source.json'),pins=panel.PINS,reader=root['frozen'][0],
               parameters=sum(v.numel() for v in fresh.parameters()),start=state(fresh))
    return cfg,p,saved,lm,packet,features,letters


def samples(packet):
    train = packet['fit']
    return dict(x=gpu(train[:,:64]),q=gpu(train[:,160:256]),
                idx=gpu(model.schedule(len(train))),Hard=gpu(packet['Hard']),Random=gpu(packet['Random']))


def development(packet):
    return np.vstack((packet['dev'][:,:64],packet['fill'])),packet['dev'][:,160:256]


def gradients(s,features):
    systems = [model.fresh(features).cuda() for _ in ARMS]
    assert state(systems[0])==state(systems[1])
    eq(model.encode(systems[0],s['q'][:64]),model.encode(systems[1],s['q'][:64]))
    for a,b in zip(*[m.parameters() for m in systems],strict=True):
        assert a.data_ptr()!=b.data_ptr()
    for m,k in zip(systems,ARMS,strict=True):
        loss,_ = model.batch_loss(m,s['x'],s['q'],s[k],s['idx'][0])
        loss.backward()
        assert loss.isfinite() and loss>0
        for name,v in m.named_parameters():
            assert v.grad is not None and v.grad.isfinite().all() and v.grad.norm()>0,name
    assert not torch.equal(systems[0].query.project.weight.grad,systems[1].query.project.weight.grad)
    return systems[0]


def pilot(out,cfg,p,saved,lm,packet,features,letters):
    audit.rebuild(out,p,packet,features)
    torch.use_deterministic_algorithms(True)
    m = gradients(samples(packet),features)
    assert state(m)==cfg['start']
    subset = model.encode(m,gpu(packet['dev'][:384,:64]))
    tested = index.build(subset)
    for ix in (np.arange(16),np.roll(np.arange(16),1)):
        rank = index.search(tested,subset,subset[ix],128)[-1]
        eq(rank,index.scan(subset,subset[ix]))
        eq(rank[:,0],ix)
    torch.use_deterministic_algorithms(False)
    with torch.no_grad():
        previous.check_rare(p[360],saved,lm,letters)
        active,_ = old.panel.split(saved,True)
        refs = old.references(lm,active,{})
    costs = {k:float(v.mean()) for k,v in refs.items()}
    assert costs==load(p[360]/'setup.json')['pilot']
    assert all(costs['suffix']-costs[k]>=.02 for k in ('full','located-96'))
    counts = dict(archives=3,fit=32768,development=16384,roles=49152,hard=32768,
                  random=32768,start=2,opportunity=512,prior=32,exact=16,damage=16,floors=probe.gates())
    assert writer.frozen((lm,))[0]==cfg['reader']
    cfg.update(pilot=costs,observations=observations(SPEC,{k:(0,v) for k,v in counts.items()}))
    print('Pilot qualified',costs,'trainable',cfg['parameters'],flush=True)
    write(out/'setup.json',cfg)


def baseline(packet,letters,save,timing):
    x,q = development(packet)
    result = {}
    for n in panel.SIZES:
        name = str(n)
        with tree.charge(timing,name):
            ref = rare_index.Rare(x[packet['bank_'+name]],letters)
            ranks,used = ref.batch(q[packet['query_'+name]])
        save('rare-'+name,dict(final=ranks,used=used,info=ref.info))
        result[name] = probe.evaluate(packet,ranks,n)
        print('Development Rare',n,result[name],flush=True)
    return result


def checkpoint(out,tag,m,verify):
    f = out/(tag+'.pt')
    if verify:
        assert digest(f)==load(out/'scores.json')['training']['hashes'][tag]
        m.load_state_dict(torch.load(f,weights_only=True,map_location='cpu'))
    else:
        with f.open('xb') as stream:
            torch.save(m.state_dict(),stream)
    return digest(f)


def optimize(m,optimizer,rates,s,k,a,b,trace):
    m.train()
    for t in range(a,b):
        optimizer.param_groups[0]['lr'] = float(rates[t])
        optimizer.zero_grad(set_to_none=True)
        loss,accuracy = model.batch_loss(m,s['x'],s['q'],s[k],s['idx'][t])
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        optimizer.step()
        trace[t] = torch.stack((loss.detach(),accuracy,norm))
        if (t+1)%128==0 and not torch.isfinite(trace[t-127:t+1]).all():
            raise ValueError('nonfinite training values')
    m.eval()


def fit(out,packet,features,letters,save,timing,verify):
    train = samples(packet)
    steps,rates = model.schedule(panel.FIT),model.rates()
    save('fit-inputs',dict(**features,steps=steps,rates=rates))
    dev_x,dev_q = map(gpu,development(packet))
    results = dict(Rare=baseline(packet,letters,save,timing['rare']))
    models = {k:model.fresh(features).cuda().eval() for k in ARMS}
    assert len({state(v) for v in models.values()})==1
    opt = {k:torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.01,fused=True)
           for k,m in models.items()}
    trace = {k:torch.empty((model.STEPS,3),device='cuda') for k in ARMS}
    keys,hashes = {},{}
    start = 0
    for step in model.CHECKS:
        for k,m in models.items():
            tag = k+'-'+str(step)
            elapsed = timing['milestones'][tag] = {}
            if step and not verify:
                clock('fit',elapsed,optimize,m,opt[k],rates,train,k,start,step,trace[k])
            hashes[tag] = checkpoint(out,tag,m,verify)
            keys[k] = {key:clock('encode-'+key,elapsed,model.encode,m,v)
                       for key,v in [('p',dev_x),('q',dev_q)]}
            save('dev-'+tag,keys[k])
            result = {}
            for n in (probe.SMALL,probe.LARGE):
                row = clock('scan-'+str(n),elapsed,probe.dev_rank,packet,keys[k],n)
                save('rank-'+tag+'-'+str(n),row)
                result[str(n)] = probe.evaluate(packet,row['final'],n)
            results[tag] = result
            print('Development',tag,result,'seconds',sum(elapsed.values()),flush=True)
        if not step:
            for field in ('p','q'):
                eq(keys['Hard'][field],keys['Random'][field])
        start = step
        if step==1024:
            values = [results[k+'-1024']['16384']['found'] for k in ARMS]
            if probe.stop_early(*values,results['Rare']['16384']['found']):
                break
    for k in ARMS:
        tag = k+'-'+str(step)
        elapsed = timing['milestones'][tag]
        final = clock('tree',elapsed,probe.dev_rank,packet,keys[k],probe.MEDIUM)
        save('tree-'+tag,final)
        results[tag]['12288'] = probe.evaluate(packet,final['final'],probe.MEDIUM)
        assert all(torch.isfinite(p).all() for p in models[k].parameters())
    def summary(key):
        return dict(full=results[key]['16384']['found'],tree=results[key]['12288']['found'])
    admitted = bool(step==model.STEPS and probe.screen(summary('Hard-4096'),summary('Rare')))
    print('Tree screen',summary('Hard-'+str(step)),summary('Rare'),'report allowed',admitted,flush=True)
    track = out/'updates.npz'
    if not verify:
        with track.open('xb') as f:
            np.savez(f,**{k:v[:step].cpu().numpy() for k,v in trace.items()})
    recorded = unpack(track)
    for k in ARMS:
        assert recorded[k].shape==(step,3) and np.isfinite(recorded[k]).all()
    return models,dict(steps=step,hashes=hashes,updates=digest(track),development=results,admit=admitted)


def retrieve_system(m,records,questions,plan,t):
    encode = lambda rows:model.encode(m,gpu(rows))
    keys = clock('write',t,encode,records)
    with tree.charge(t,'build'):
        objects = []
        for ix in plan['bank']:
            packet = keys[ix]
            objects.append((index.build(packet),packet))
    q = clock('queries',t,encode,questions)
    final,visits = clock('tree',t,index.multiple,objects,q)
    details = dict(keys=keys,q=q,final=final,**visits)
    for name,i in [('layout',0),('summary',1)]:
        details[name] = np.stack([item[0][i] for item in objects])
    return details


@torch.no_grad()
def report(saved,src,models,lm,save,times):
    active,fill = old.panel.split(saved,False)
    plan = unpack(src/'bank-24576.npz')
    x = np.vstack((active[:,:64],fill))
    q = active[:,160:256]
    observed = q[plan['query'].ravel()]
    details,stats,choices = {},{},{}
    for k,m in models.items():
        t = times[k] = {}
        z = details[k] = retrieve_system(m,x,observed,plan,t)
        stats[k] = dict(tree=probe.reporting(plan,z['final']))
    price = probe.spend(stats['Hard']['tree']['found'])
    print('Report coverage',stats,'reader allowed',price,flush=True)
    if price:
        for k,z in details.items():
            t = times[k]
            with tree.charge(t,'fetch'):
                gathered = x[banks.gather(plan,z['final'])]
            costs = clock('price',t,old.price,lm,gathered,observed)
            ref = clock('reference',t,old.prior.reference_cost,lm,observed)
            chosen = clock('guard',t,tree.price,costs,ref,24576)
            row = dict(final=z['final'],observed=costs,reference=ref,**chosen)
            save('choice-'+k,row)
            choices[k] = row
    for k,z in details.items():
        with tree.charge(times[k],'control-scan'):
            z['scan'] = np.stack([index.scan(z['keys'][bank],question) for bank,question in
                                 zip(plan['bank'],np.split(z['q'],2),strict=True)])
        save('report-'+k,z)
        stats[k]['scan'] = probe.reporting(plan,z['scan'])
    report = dict(search=stats,read=price,decision='negative')
    if price:
        refs = old.same_refs(unpack(src/'references.npz'),96)
        reads = old.read(lm,plan,choices,x,q,active[:,256:],refs['suffix'],times)
        for k,a in reads.items():
            save('read-'+k,a)
            times[k]['total'] -= times[k]['build']+times[k]['write']
        choices['Rare'] = previous.older(src,96,'choice','Rare')
        reads['Rare'] = previous.older(src,96,'read','Rare')
        report.update(probe.compare(plan,choices,reads,refs))
    return report


def main(mode,out,data,cache):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.12)
    cfg,p,saved,lm,packet,features,letters = inputs(out,data,cache)
    if mode=='preflight':
        return pilot(out,cfg,p,saved,lm,packet,features,letters)
    setup = load(out/'setup.json')
    assert all(v['value']==0 for v in setup.pop('observations'))
    assert setup.pop('pilot') and setup==cfg
    verify = mode=='verify'
    raw = {}
    timing = dict(rare={},milestones={},report={})
    def save(key,fields):
        raw[key] = reader.store(out,key,fields,verify)
    torch.use_deterministic_algorithms(True)
    models,training = fit(out,packet,features,letters,save,timing,verify)
    torch.use_deterministic_algorithms(False)
    result = dict(setup=digest(out/'setup.json'),raw=raw,training=training,decision='negative')
    if training['admit']:
        result['report'] = report(saved,p[360],models,lm,save,timing['report'])
        result['decision'] = result['report']['decision']
    assert writer.frozen((lm,))[0]==cfg['reader']
    if verify:
        assert result==load(out/'scores.json')
        write(out/'verified.json',result)
    else:
        write(out/'timings.json',timing)
        write(out/'scores.json',result)
    print('Primary',result['decision'],'tested on report',training['admit'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==5
    main(sys.argv[1],*map(Path,sys.argv[2:]))
