"""F367. Equal-byte comparison with F357 on the same passages and starts."""
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

import subword_binary as two
import subword_bitdepth as deep
import subword_fixedbytes as fixed
import subword_precision as precision
import subword_trits as hybrid
import trit_wire
from subword_common import HERE,Step,bind,digest,fingerprint,load,observations,stream,vector,write
from subword_recursion import panel
from subword_tree import Tree,BATCH,objective

SPEC = HERE.parent/'tasks/00355-subword-shortbits.json'
EXTRA = ('subword_shortbits','audit367','test_subword_shortbits')
STEPCHECKS,STEPS = deep.CHECKS,deep.STEPS
ARMS = ('Hybrid','Two')
OLD = ('Three3','Four4','Hybrid','Learned')


def wire_model(name):
    assert name in ARMS
    return hybrid.Compact('Hybrid') if name=='Hybrid' else two.Binary(2)


def fresh(folder,name):
    model = wire_model(name)
    state = torch.load(folder/'Random/Mean.pt',map_location='cpu',weights_only=True)
    assert state['levels'].shape==(5,256)
    state['levels'] = state['levels'][:3].clone()
    model.load_state_dict(state)
    for k,v in model.state_dict().items():
        assert torch.equal(state[k],v)
    return model.cuda()


def inputs(f257,f266,f270,f280,f324,f357):
    cfg,src,top,_ = fixed.source(f257,f266,f324)
    extra = bind(f257,SPEC,[*deep.MODULES,*EXTRA])
    cfg['spec_sha256'] = extra['spec_sha256']
    cfg['code'].update(extra['code'])
    for number,path,arm in [(270,f270,'Two'),(280,f280,'Hybrid'),(357,f357,None)]:
        setup,record = load(path/'setup.json'),load(path/'verified.json')
        assert record==load(path/'scores.json') and record['setup']==digest(path/'setup.json')
        for k in ('device','f257','torch','numpy'):
            assert cfg[k]==setup[k]
        for k in cfg['code'].keys() & setup['code'].keys():
            assert cfg['code'][k]==setup['code'][k]
        cfg[f'f{number}'] = digest(path/'verified.json')
        if arm:
            trace = record['updates'][arm]
            assert digest(path/(arm+'.pt'))==trace['weights'] and digest(path/(arm+'.npz'))==trace['raw']
    assert record['decision']=='negative'
    assert set(record['training'])==set(deep.ARMS)
    for k,trace in record['training'].items():
        assert trace['steps']==STEPS and trace['reason']=='complete'
        assert trace['weights']==digest(f357/(k+'.pt'))
    for k in ('f266','f280','f324'):
        assert cfg[k]==setup[k]
    assert record['literal']['bytes']==setup['literal_bytes']
    report = np.ascontiguousarray(src[:,:256])
    val = stream(f257,'validation')[np.arange(64)[:,None]*1536+np.arange(256)].astype('i8')
    before = {}
    for label in OLD:
        for ext in ('.bin','.npz'):
            file = label+ext
            assert digest(f357/file)==record['raw'][file]
        with np.load(f357/(label+'.npz')) as z:
            before[label] = z['pred'].reshape(report.shape)==report
            assert z['wire'].tobytes()==(f357/(label+'.bin')).read_bytes()
        assert before[label].mean()==record['arms'][label]['acc']
    rows,rates,manifest = deep.schedule(stream(f257,'train'))
    assert manifest==setup['draws']
    cfg.update(draws=manifest,literal_bytes=setup['literal_bytes'])
    return cfg,report,val,top,rows.reshape(-1,64),rates,before


def encode(model,x,name):
    values,_ = two.encode(model,np.asarray(x,dtype="i8").reshape(-1,64))
    if name=='Hybrid':
        wire = hybrid.transmit(values,'Hybrid')
        return values,wire,trit_wire.unpack(wire,'Hybrid','cuda')
    assert name=='Two'
    raw = two.transmit(model,values)
    return values,raw,precision.unpack(raw,2,'cuda')


def choices(model,wire,name):
    if name=='Hybrid':
        return hybrid.decode(model,wire)[0]
    return precision.decode(model,wire,2,'root')[0]


def validate(model,val,name):
    _,raw,_ = encode(model,val,name)
    return choices(model,raw,name).reshape(val.shape)


def qualify(out,cfg,report,top,rows,f257,f270,f280,f324,f357):
    assert len(np.unique(report,axis=0))==512
    stats = {}
    for name,path,x,baseline in [('Two',f270,panel(f257,'report'),f270/'Two.npz'),
                                 ('Hybrid',f280,report,f357/'Hybrid.npz')]:
        model = wire_model(name)
        model.load_state_dict(torch.load(path/(name+'.pt'),map_location='cpu',weights_only=True))
        model.cuda()
        _,packet,_ = encode(model,x,name)
        pred = choices(model,packet,name)
        with np.load(baseline) as z:
            np.testing.assert_array_equal(z['wire'],packet)
            np.testing.assert_array_equal(z['pred'],pred)
        stats['original'+name] = float((pred==x.reshape(-1,64)).mean())
    batch = torch.as_tensor(rows[:BATCH],device='cuda',dtype=torch.long)
    initial = None
    for name in ARMS:
        model = fresh(f324,name)
        before = vector(model)
        if initial is None:
            initial = before
        assert torch.equal(initial,before)
        src = report.copy()
        values,wire,_ = encode(model,src,name)
        src.fill(0)
        p = choices(model,wire,name).reshape(report.shape)
        donor = choices(model,np.roll(wire,len(wire)//2,axis=0),name).reshape(report.shape)
        np.testing.assert_array_equal(donor,np.roll(p,len(p)//2,axis=0))
        assert np.any(p!=donor)
        fp = precision.pack(values,16)
        read = precision.decode(model,fp,16,'root')[0].reshape(report.shape)
        with np.load(f324/'Random.npz') as z:
            np.testing.assert_array_equal(report,z['ids'])
            np.testing.assert_array_equal(fp,z['wire3'])
            np.testing.assert_array_equal(read,z['pred'][3,0])
        stats[name] = [float((report==a).mean()) for a in (p,read,donor)]
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
            root = model.tree(batch)[-1]
            logits = model.descend(root,3)[0]
            loss = F.cross_entropy(logits.flatten(0,1).float(),batch.flatten())
        source,_,expected = encode(model,rows[:BATCH],name)
        assert torch.equal(root,expected)
        source = source.detach().requires_grad_(True)
        test = trit_wire.channel(source,name) if name=='Hybrid' else two.channel(source,2,model.alpha)
        g = torch.randn_like(test)
        assert torch.equal(torch.autograd.grad((test*g).sum(),source)[0],g)
        loss.backward()
        for t in (model.levels,model.queries,model.positions):
            assert torch.isfinite(t.grad).all() and (t.grad.norm(dim=-1)>0).all()
        model = fresh(f324,name)
        step = Step(model,batch,objective)
        assert torch.equal(before,vector(model))
        assert step.opt.state and all(not v.any() for s in step.opt.state.values() for v in s.values())
        for rate in (0.,1e-5):
            result = step(batch,torch.tensor(rate,device='cuda'))
            assert result.shape==(7,) and torch.isfinite(result).all() and result[1]>0
            assert torch.equal(before,vector(model))==(rate==0.)
        del step,model
    n = int(np.isin(report,top).sum())
    counts = dict(streams=3,finished=3,schedule=STEPS*8,report=512,common=n,tail=report.size-n,
                  types=len(np.unique(report)),reference=3,donor=2,gradients=2,wire=2048,update=2)
    cfg.update(initial=fingerprint(initial.cpu().numpy()),baseline=stats,
               observations=observations(SPEC,{k:(0,v) for k,v in counts.items()}))
    print('Checks',counts,'starting scores',stats,flush=True)
    write(out/'setup.json',cfg)


def train(out,label,model,rows,rates,initial,val,finish):
    assert rows.shape==(STEPS*BATCH,64)
    batches = rows.reshape(STEPS,BATCH,64)
    rate = torch.as_tensor(rates,device='cuda')
    step = Step(model,batches[0],objective)
    assert fingerprint(vector(model).cpu().numpy())==initial
    trace = torch.empty((STEPS,7),device='cuda')
    log,history,clock = {},{},[]
    torch.cuda.synchronize()
    start = time.monotonic()
    for i in range(STEPS+1):
        if i:
            trace[i-1].copy_(step(batches[i-1],rate[i-1]))
        if i and i%100==0:
            assert torch.isfinite(trace[i-100:i]).all()
        expired = False
        if i and i%1000==0:
            now = time.monotonic()
            clock.append(now-start)
            expired = i<STEPS and (now>=finish or now-start>=1350)
            print(label,i,clock[-1],trace[i-100:i,0].mean().item(),flush=True)
        if i in STEPCHECKS or expired:
            y = log[str(i)] = validate(model,val,label)
            history[str(i)] = dict(acc=float((y==val).mean()),donor=float((np.roll(y,32,0)==val).mean()))
            print(label,'validation',i,history[str(i)],flush=True)
            reason = deep.stop(history,i,expired)
            if reason!='complete':
                break
    elapsed = time.monotonic()-start
    path,updates = out/(label+'.pt'),out/(label+'-steps.npz')
    torch.save(model.state_dict(),path)
    with updates.open('xb') as f:
        np.savez(f,loss=trace[:i].cpu().numpy(),rates=rates[:i],seconds=clock,**log)
    return dict(reason=reason,steps=i,seconds=elapsed,weights=digest(path),log=digest(updates),history=history)


def fits(out,f324,cfg,rows,rates,val):
    deadline = time.monotonic()+2700
    result = {}
    data = torch.as_tensor(rows,device='cuda',dtype=torch.long)
    assert fingerprint(data.cpu().numpy().astype('<u2'))==cfg['draws']['Random']
    for label in ARMS:
        if time.monotonic()>=deadline:
            break
        info = train(out,label,fresh(f324,label),data,rates,cfg['initial'],val,deadline)
        if info['reason']!='complete':
            return {**result,label:info}
        result[label] = info
    return result


def evaluate(out,label,channel,weights,report,top,verify):
    key = label+'-'+channel
    model = wire_model(channel)
    model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    model.cuda().eval().requires_grad_(False)
    path,raw = out/(key+'.npz'),out/(key+'.bin')
    prior,gap = None,None
    if verify:
        with np.load(path) as z:
            prior = dict(z)
    driver = hybrid if channel=='Hybrid' else two
    record = driver.evaluate(model,report.reshape(-1,64),prior=prior)
    if verify:
        assert set(record)==set(prior)
        gap = float(np.max(np.abs(record['cost']-prior['cost'])))
        assert gap<=1e-5 and raw.read_bytes()==prior['wire'].tobytes()
        for k,x in record.items():
            if k!='cost':
                np.testing.assert_array_equal(x,prior[k])
        record = prior
    else:
        with path.open('xb') as f:
            np.savez(f,**record)
        with raw.open('xb') as f:
            f.write(record['wire'].tobytes())
    pred = record['pred'].reshape(report.shape)
    hits = pred==report
    stats = fixed.measure(report,top,64,1.5 if channel=='Hybrid' else 2,pred,
                          record['cost'].reshape(report.shape),record['donor'].reshape(report.shape),
                          record['wire'].reshape(len(report),-1))
    assert stats['bytes']*len(report)==raw.stat().st_size
    swapped = record['replaced']==report.reshape(-1,64)
    high = record['unconstrained'].reshape(report.shape)==report
    stats.update(exact128=int(hits.reshape(-1,128).all(1).sum()),fp=float(high.mean()),
                 fp_whole=int(high.all(1).sum()),halves=swapped.reshape(2,-1,2,32).mean((1,3)).tolist(),
                 weights=weights.stat().st_size,total=weights.stat().st_size+raw.stat().st_size)
    print(key,stats,flush=True)
    return stats,hits,gap


def decide(training,arms,hits):
    primary = {'Hybrid-Hybrid':'Three3','Two-Two':'Four4'}
    pairs = {}
    for left,right in [*primary.items(),('Hybrid-Hybrid','Hybrid'),('Hybrid-Hybrid','Learned'),
                       ('Two-Two','F270-Two')]:
        if left in hits:
            delta = hits[left].mean(1)-hits[right].mean(1)
            sample = np.random.default_rng(3571).integers(len(delta),size=(5000,len(delta)))
            pairs[left+'/'+right] = dict(estimate=float(delta.mean()),
                                          ci95=np.quantile(delta[sample].mean(1),[.025,.975]).tolist())
    if not all(training.get(k,{}).get('reason')=='complete' for k in ARMS):
        return dict(decision='inconclusive',paired=pairs)
    checks,quality = {},{}
    for left,right in primary.items():
        row = arms[left]
        result = pairs[left+'/'+right]
        checks[left] = (result['estimate']>=.02 and result['ci95'][0]>0 and row['acc']-row['shuffle']>=.30)
        quality[left] = row['acc']>=(.90 if left=='Hybrid-Hybrid' else .95)
    return dict(decision='success' if all(checks.values()) else 'negative',checks=checks,quality=quality,paired=pairs)


def run(mode,out,f257,f266,f270,f280,f324,f357):
    torch.set_float32_matmul_precision('highest')
    cfg,report,val,top,rows,rates,hits = inputs(f257,f266,f270,f280,f324,f357)
    if mode=='preflight':
        out.mkdir(parents=True,exist_ok=True)
        return qualify(out,cfg,report,top,rows,f257,f270,f280,f324,f357)
    known = load(out/'setup.json')
    initial = known.pop('initial')
    assert known.pop('baseline') and known.pop('observations') and known==cfg
    verify = mode=='verify'
    if verify:
        saved = load(out/'scores.json')
        training = saved['training']
    else:
        assert {p.name for p in out.iterdir()}=={'setup.json'}
        training = fits(out,f324,dict(cfg,initial=initial),rows,rates,val)
    errors,arms = {},{}
    for name in [*training,'F270']:
        if name=='F270':
            path = f270/'Two.pt'
            formats = ('Two',)
        else:
            fit = training[name]
            path = out/(name+'.pt')
            trace = out/(name+'-steps.npz')
            assert fit['weights']==digest(path) and fit['log']==digest(trace)
            model = fresh(f324,name)
            model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            with np.load(trace) as z:
                np.testing.assert_array_equal(validate(model,val,name),z[str(fit['steps'])])
            formats = ARMS
        for channel in formats:
            key = name+'-'+channel
            arms[key],hits[key],errors[key] = evaluate(out,name,channel,path,report,top,verify)
    raw = {k+ext:digest(out/(k+ext)) for k in arms for ext in ('.bin','.npz')}
    result = dict(setup=digest(out/'setup.json'),training=training,arms=arms,raw=raw,
                  **decide(training,arms,hits))
    if verify:
        assert result==saved
        write(out/'agreement.json',errors)
        write(out/'verified.json',result)
    else:
        write(out/'scores.json',result)
    print(result['decision'],result['paired'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==9 and sys.argv[1] in ('preflight','run','verify')
    run(sys.argv[1],*map(Path,sys.argv[2:]))
