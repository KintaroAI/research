"""F346. Matched continuation with or without F266's four-bit saved roots in training."""
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

import subword_fixedbytes as fixed
from audit266 import pack_reference
from subword_codec import unit
from subword_common import HERE,Step,cosine,digest,fingerprint,load,observations,stream,vector,write
from subword_precision import pack,unpack,check_inverse
from subword_tree import Tree,objective,BATCH

SPEC = HERE.parent/'tasks/00334-subword-fourbits.json'
EXTRA = ('subword_fourbits','test_subword_fourbits','audit346')
CHECKS = (0,500,2000,5000,10000,16000,24000)
ARMS = ('Four','Control')
STEPS = CHECKS[-1]


def channel(x):
    """Forward equals packing followed by unpacking. Backward is the identity."""
    source = x.detach()
    t = (source.double()*(16/2.75)).clamp(-1,1)
    bins = torch.floor((t+1)*7.5+.5)
    y = unit((bins.float()*2-15)*(2.75/(16*15))).half().float()
    return y+(x-source)


class Short(Tree):
    def __init__(self,arm):
        super().__init__('Mean')
        assert arm in ARMS
        self.quantized = arm=='Four'

    def tree(self,ids):
        levels = super().tree(ids)
        if self.quantized:
            levels[-1] = channel(levels[-1])
        return levels


def fresh(f324,name,arm):
    model = Short(arm)
    params = torch.load(f324/name/'Mean.pt',map_location='cpu',weights_only=True)
    assert params['levels'].shape==(5,256)
    params['levels'] = params['levels'][:3].clone()
    model.load_state_dict(params)
    for k,t in model.state_dict().items():
        assert torch.equal(t,params[k])
    return model.cuda()


def schedule(source,steps=STEPS):
    starts = np.random.default_rng(3461).integers(len(source)-255,size=(steps,8))
    plain = np.lib.stride_tricks.sliding_window_view(source,256)[starts.ravel()].reshape(-1,64)
    assert not np.shares_memory(source,plain)
    rows = plain.copy()
    columns = np.empty((len(rows),8),dtype='u1')
    rng = np.random.default_rng(3462)
    for i in range(0,len(columns),8192):
        group = columns[i:i+8192]
        order = rng.random((len(group),64))
        group[:] = np.sort(order.argpartition(7,axis=1)[:,:8],axis=1)
    assert np.all(columns[:,1:]>columns[:,:-1]) and columns.max()<64
    values = np.random.default_rng(3463).integers(10000,size=columns.shape,dtype='<u2')
    rows[np.arange(len(rows))[:,None],columns] = values
    rates = cosine(steps,1000,.00015)
    info = dict(starts=fingerprint(starts),rates=fingerprint(rates),positions=fingerprint(columns),
                values=fingerprint(values),changed=int(np.count_nonzero(rows!=plain)),
                Plain=fingerprint(plain),Random=fingerprint(rows))
    return dict(Plain=plain,Random=rows),rates,info


def inputs(f257,f266,f324,f343):
    cfg,all_ids,top,_ = fixed.source(f257,f266,f324)
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    cfg['spec_sha256'] = digest(SPEC)
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in EXTRA})
    base,record = load(f343/'setup.json'),load(f343/'verified.json')
    assert record==load(f343/'scores.json') and record['decision']=='success'
    assert record['setup']==digest(f343/'setup.json')
    for k in ('device','f257','f266','f324','torch','numpy'):
        assert cfg[k]==base[k]
    for k,v in base['code'].items():
        assert cfg['code'][k]==v
    cfg['f343'] = digest(f343/'verified.json')
    report = np.ascontiguousarray(all_ids[:,:256])
    validation = stream(f257,'validation')[np.arange(64)[:,None]*1536+np.arange(256)].astype('i8')
    markers = {}
    for key in ('Plain_256_128_8','Plain_256_64_4','Random_256_64_4'):
        path = f343/(key+'.npz')
        assert digest(path)==record['raw'][path.name]
        with np.load(path,allow_pickle=False) as z:
            name,label = key.split('_',1)
            markers[key] = dict(wire=z['wire'],pred=z['pred'])
            assert (z['pred']==report).mean()==record['arms'][name][label]['acc']
    batches,rates,manifest = schedule(stream(f257,'train'))
    cfg['draws'] = manifest
    return cfg,report,validation,top,markers,batches,rates


@torch.no_grad()
def encode(model,ids):
    levels = []
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        x = torch.as_tensor(ids,device='cuda',dtype=torch.long)
        for block in x.reshape(-1,64).split(BATCH):
            root = Tree.tree(model,block)[-1]
            levels.append(root)
    values = torch.cat(levels)
    wire = pack(values,4)
    decoded = unpack(wire,4,'cuda')
    assert torch.equal(channel(values),decoded)
    return values,wire.reshape(len(ids),-1),pack(values,16).reshape(len(ids),-1)


def validate(model,val):
    _,wire,_ = encode(model,val)
    return fixed.decode(model,wire,256,64,4)[0]


def qualify(out,f324,cfg,report,top,markers,batches):
    stats,weights = {},{}
    assert len(np.unique(report,axis=0))==512
    for name in fixed.ARMS:
        initial = None
        for arm in ARMS:
            model = fresh(f324,name,arm)
            before = vector(model)
            if initial is None:
                initial = before
            assert torch.equal(before,initial)
            batch = torch.as_tensor(batches[name][:BATCH],device='cuda',dtype=torch.long)
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
                root = model.tree(batch)[-1]
            actual = encode(model,batches[name][:BATCH].reshape(-1,256))[0]
            assert torch.equal(root,channel(actual) if arm=='Four' else actual)
            if arm=='Four':
                y = actual.detach().requires_grad_(True)
                target = torch.randn_like(y)
                slope, = torch.autograd.grad((channel(y)*target).sum(),y)
                assert torch.equal(slope,target)
                src = report.copy()
                values,wire,fp = encode(model,src)
                src.fill(0)
                np.testing.assert_array_equal(wire.reshape(-1,256),pack_reference(values.cpu().numpy(),4))
                check_inverse(wire.reshape(-1,256),4,unpack(wire.reshape(-1,256),4,'cuda'))
                ref = markers[name+'_256_64_4']
                np.testing.assert_array_equal(wire,ref['wire'])
                pred = fixed.decode(model,wire,256,64,4)[0]
                np.testing.assert_array_equal(pred,ref['pred'])
                donor = fixed.decode(model,np.roll(wire,256,axis=0),256,64,4)[0]
                np.testing.assert_array_equal(donor,np.roll(pred,256,axis=0))
                with np.load(f324/(name+'.npz'),allow_pickle=False) as z:
                    np.testing.assert_array_equal(report,z['ids'])
                    np.testing.assert_array_equal(fp.reshape(-1,1024),z['wire3'])
                    words = fixed.decode(model,fp,256,64,16)[0]
                    np.testing.assert_array_equal(words,z['pred'][3,0])
                stats[name] = [float((p==report).mean()) for p in (pred,words,donor)]
                assert stats[name][0]-stats[name][2]>.30
                with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
                    logits,_ = model.descend(root,3)
                    error = torch.nn.functional.cross_entropy(logits.flatten(0,1).float(),batch.flatten())
                error.backward()
                for t in (model.levels,model.queries,model.positions):
                    assert torch.isfinite(t.grad).all() and t.grad.norm()>0
            # Keep eager graph nodes off the step capture stream in both arms.
            model = fresh(f324,name,arm)
            step = Step(model,batch,objective)
            assert torch.equal(before,vector(model))
            assert step.opt.state and all(not v.any() for s in step.opt.state.values() for v in s.values())
            for rate in (0.,1e-5):
                diagnostic = step(batch,torch.tensor(rate,device='cuda'))
                assert diagnostic.shape==(7,) and torch.isfinite(diagnostic).all() and diagnostic[1]>0
                assert torch.equal(before,vector(model))==(rate==0.)
            del step,model
        weights[name] = fingerprint(initial.cpu().numpy())
    count = int(np.isin(report,top).sum())
    counts = dict(streams=3,checkpoints=2,schedule=STEPS*8,unique=512,common=count,
                  remaining=report.size-count,types=len(np.unique(report)),reference=4,
                  donor=2,gradient=2,packing=2048,update=4)
    cfg.update(initial=weights,baseline=stats,observations=observations(SPEC,{k:(0,v) for k,v in counts.items()}))
    print('Control readback, FP16 and donor',stats,'checks',counts)
    write(out/'setup.json',cfg)


def stop(history,i,expired):
    if expired:
        return 'budget'
    if i==10000:
        test = [history[str(t)] for t in (5000,10000)]
        if max(q['acc'] for q in test)<.60 or max(q['acc']-q['donor'] for q in test)<.30:
            return 'weak'
    return 'complete'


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
            expired = i<STEPS and (now>=finish or now-start>=1200)
            print(label,i,clock[-1],trace[i-100:i,0].mean().item(),flush=True)
        if i in CHECKS or expired:
            y = log[str(i)] = validate(model,val)
            history[str(i)] = dict(acc=float((y==val).mean()),donor=float((np.roll(y,32,0)==val).mean()))
            print(label,'validation',i,history[str(i)],flush=True)
            reason = stop(history,i,expired)
            if reason!='complete':
                break
    elapsed = time.monotonic()-start
    path,updates = out/(label+'.pt'),out/(label+'-steps.npz')
    torch.save(model.state_dict(),path)
    with updates.open('xb') as f:
        np.savez(f,loss=trace[:i].cpu().numpy(),rates=rates[:i],seconds=clock,**log)
    return dict(reason=reason,steps=i,seconds=elapsed,weights=digest(path),log=digest(updates),history=history)


def fits(out,f324,cfg,batches,rates,val):
    result = {}
    finish = time.monotonic()+3900
    for name in fixed.ARMS:
        rows = torch.as_tensor(batches[name],device='cuda',dtype=torch.long)
        assert fingerprint(rows.cpu().numpy().astype('<u2'))==cfg['draws'][name]
        for arm in ARMS:
            if time.monotonic()>=finish:
                return result
            label = name+arm
            info = train(out,label,fresh(f324,name,arm),rows,rates,cfg['initial'][name],val,finish)
            result[label] = info
            if info['reason']!='complete':
                break
        del rows
    return result


def evaluate(out,label,model,report,old,verify):
    path = out/(label+'.npz')
    _,wire,fp = encode(model,report)
    if verify:
        with np.load(path,allow_pickle=False) as z:
            original = dict(z)
        np.testing.assert_array_equal(wire,original['wire'])
        np.testing.assert_array_equal(fp,original['fp'])
        wire,fp = original['wire'],original['fp']
    pred,bits = fixed.decode(model,wire,256,64,4,report,verify)
    donor = fixed.decode(model,np.roll(wire,256,0),256,64,4)[0]
    np.testing.assert_array_equal(donor,np.roll(pred,256,0))
    full = fixed.decode(model,fp,256,64,16)[0]
    archived = fixed.decode(model,old,256,64,4)[0]
    result = dict(wire=wire,fp=fp,pred=pred,bits=bits,donor=donor,full=full,archived=archived)
    if verify:
        for key,a in result.items():
            if key!='bits':
                np.testing.assert_array_equal(a,original[key])
        error = float(np.max(np.abs(bits-original['bits'])))
        assert error<=1e-5
        return original,error
    with path.open('xb') as f:
        np.savez(f,**result)
    return result,None


def metric(record,ids,top):
    q = fixed.measure(ids,top,64,4,record['pred'],record['bits'],record['donor'],record['wire'])
    for k in ('full','archived'):
        mask = record[k]==ids
        q[k] = dict(acc=float(mask.mean()),whole=int(mask.all(1).sum()),exact=int(mask.reshape(-1,64).all(1).sum()))
    return q


def criteria(measures,training,hits,reference,name):
    a,b = (name+arm for arm in ARMS)
    if any(training.get(k,{}).get('reason')!='complete' for k in (a,b)):
        return dict(decision='inconclusive')
    contrast = {}
    for label,control in (('control',hits[b]),('eight',reference)):
        x = hits[a]
        delta = x.mean(1)-control.mean(1)
        sample = np.random.default_rng(3461).integers(len(x),size=(5000,len(x)))
        contrast[label] = dict(estimate=float(delta.mean()),
                               ci95=np.quantile(delta[sample].mean(1),[.025,.975]).tolist())
    checks = dict(eight=contrast['eight']['estimate']>0,control=contrast['control']['estimate']>=.02,
                  positive=all(p['ci95'][0]>0 for p in contrast.values()),
                  donor=measures[a]['acc']-measures[a]['shuffle']>=.30)
    return dict(decision='success' if all(checks.values()) else 'negative',checks=checks,paired=contrast)


def run(mode,out,f257,f266,f324,f343):
    torch.set_float32_matmul_precision('highest')
    cfg,report,val,top,markers,batches,rates = inputs(f257,f266,f324,f343)
    if mode=='preflight':
        out.mkdir(parents=True,exist_ok=True)
        return qualify(out,f324,cfg,report,top,markers,batches)
    known = load(out/'setup.json')
    initial = known.pop('initial')
    assert known.pop('baseline') and known.pop('observations') and known==cfg
    verify = mode=='verify'
    if verify:
        saved = load(out/'scores.json')
        training = saved['training']
    else:
        assert not list(out.glob('*.pt')) and not list(out.glob('*.npz')) and not (out/'scores.json').exists()
        training = fits(out,f324,dict(cfg,initial=initial),batches,rates,val)
    errors,hits,arms,raw,pairs = {},{},{},{},{}
    for name in fixed.ARMS:
        for arm in ARMS:
            label = name+arm
            if label not in training:
                continue
            trace = training[label]
            assert trace['weights']==digest(out/(label+'.pt')) and trace['log']==digest(out/(label+'-steps.npz'))
            model = fresh(f324,name,arm)
            model.load_state_dict(torch.load(out/(label+'.pt'),map_location='cpu',weights_only=True))
            with np.load(out/(label+'-steps.npz'),allow_pickle=False) as z:
                np.testing.assert_array_equal(validate(model,val),z[str(trace['steps'])])
            record,errors[label] = evaluate(out,label,model,report,markers[name+'_256_64_4']['wire'],verify)
            hits[label] = record['pred']==report
            raw[label] = digest(out/(label+'.npz'))
            arms[label] = metric(record,report,top)
            print(label,arms[label],flush=True)
        pairs[name] = criteria(arms,training,hits,markers['Plain_256_128_8']['pred']==report,name)
    result = dict(setup=digest(out/'setup.json'),training=training,arms=arms,raw=raw,pairs=pairs,
                  decision=pairs['Plain']['decision'])
    if verify:
        assert result==saved
        write(out/'agreement.json',errors)
        write(out/'verified.json',result)
    else:
        write(out/'scores.json',result)
    print(result['decision'],pairs)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==7 and sys.argv[1] in ('preflight','run','verify')
    run(sys.argv[1],*map(Path,sys.argv[2:]))
