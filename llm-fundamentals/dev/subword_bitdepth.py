"""F357. Quantization-aware training of 128-ID binary trees on the same subword passages."""
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

import audit357 as audit
import bitdepth_wire as wire
import dictionary_root
import subword_dictionary
import subword_fixedbytes as fixed
import subword_trits
from subword_common import HERE,Step,bind,cosine,digest,fingerprint,load,observations,stream,vector,write
from subword_recursion import panel
from subword_tree import Tree,objective

SPEC = HERE.parent/'tasks/00345-subword-bitdepth.json'
MODULES = ['audit270','subword_binary','trit_wire','subword_trits','audit280','dictionary_root',
           'subword_dictionary','audit291','subword_bitdepth','bitdepth_wire','test_subword_bitdepth','audit357']
CHECKS = (0,500,2000,5000,10000,20000,30000)
ARMS = dict(Three=3,Control=16,Four=4)
STEPS = CHECKS[-1]
BATCH = 16


class Middle(Tree):
    def __init__(self,bits):
        super().__init__('Mean')
        self.levels = nn.Parameter(self.levels.detach()[[0,1,2,2]])
        self.bits = bits

    def full(self,ids):
        levels = super().tree(ids)
        levels.append(self.merge(levels[-1],4))
        return levels

    def tree(self,ids):
        levels = self.full(ids)
        levels[-1] = wire.channel(levels[-1],self.bits)
        return levels

    def objective(self,ids):
        clean = self.tree(ids)
        roots,edges = clean[-1],[]
        for d in range(4,0,-1):
            down = self.expand(roots,d)
            target = clean[d-1].detach()
            edges.append((1-F.cosine_similarity(down[:len(target)],target,dim=-1)).mean())
            roots = torch.cat((clean[d-1],down),dim=0)
        logits = self.read(roots).float()
        losses = F.cross_entropy(logits.flatten(0,1),ids.flatten().repeat(5),reduction='none')
        ce = losses.reshape(5,-1).mean(1)
        aux = torch.stack(edges).mean()
        return ce.mean()+.5*aux,*ce.unbind(),aux


def fresh(f324,bits):
    model = Middle(bits)
    params = torch.load(f324/'Random/Mean.pt',map_location='cpu',weights_only=True)
    assert params['levels'].shape==(5,256)
    params['levels'] = params['levels'][:4].clone()
    model.load_state_dict(params)
    for k,t in model.state_dict().items():
        assert torch.equal(t,params[k])
    return model.cuda()


def schedule(source,steps=STEPS):
    starts = np.random.default_rng(3571).integers(len(source)-255,size=(steps,8))
    plain = np.lib.stride_tricks.sliding_window_view(source,256)[starts.ravel()].reshape(-1,64)
    assert not np.shares_memory(source,plain)
    rows = plain.copy()
    columns = np.empty((len(rows),8),dtype='u1')
    rng = np.random.default_rng(3572)
    for i in range(0,len(columns),8192):
        group = columns[i:i+8192]
        order = rng.random((len(group),64))
        group[:] = np.sort(order.argpartition(7,axis=1)[:,:8],axis=1)
    assert np.all(columns[:,1:]>columns[:,:-1]) and columns.max()<64
    values = np.random.default_rng(3573).integers(10000,size=columns.shape,dtype='<u2')
    rows[np.arange(len(rows))[:,None],columns] = values
    rates = cosine(steps,1000,.00015)
    info = dict(starts=fingerprint(starts),rates=fingerprint(rates),positions=fingerprint(columns),
                values=fingerprint(values),changed=int(np.count_nonzero(rows!=plain)),
                Plain=fingerprint(plain),Random=fingerprint(rows))
    return rows.reshape(-1,128),rates,info


def inputs(f257,f266,f280,f319,f324,f343):
    cfg,all_ids,top,_ = fixed.source(f257,f266,f324)
    assert torch.cuda.current_device()==0 and torch.cuda.device_count()>=2, 'Expose the 4090 then 3090 for historical readback'
    cfg['legacy_device'] = torch.cuda.get_device_name(1)
    assert '3090' in cfg['legacy_device']
    extra = bind(f257,SPEC,MODULES)
    cfg['spec_sha256'] = extra['spec_sha256']
    cfg['code'].update(extra['code'])
    for tag,path,name in [('f343',f343,None),('f280',f280,'Hybrid'),('f319',f319,'Learned')]:
        base,record = load(path/'setup.json'),load(path/'verified.json')
        assert record==load(path/'scores.json') and record['setup']==digest(path/'setup.json')
        assert base['f257']==cfg['f257']
        for k in base['code'].keys() & cfg['code'].keys():
            assert cfg['code'][k]==base['code'][k]
        if name:
            assert base['device']==cfg['legacy_device' if name=='Learned' else 'device']
            info = record['updates'][name]
            assert info['weights']==digest(path/(name+'.pt')) and info['raw']==digest(path/(name+'.npz'))
        else:
            for k in ('device','f266','f324','torch','numpy'):
                assert base[k]==cfg[k]
            marker = 'Random_512_128_4.npz'
            assert digest(path/marker)==record['raw'][marker]
        cfg[tag] = digest(path/'verified.json')
    report = np.ascontiguousarray(all_ids[:,:256])
    validation = stream(f257,'validation')[np.arange(64)[:,None]*1536+np.arange(256)].astype('i8')
    freq = load(f257/'verified.json')['splits']['train']['frequencies']
    np.testing.assert_array_equal(freq,np.bincount(stream(f257,'train'),minlength=10000))
    batches,rates,manifest = schedule(stream(f257,'train'))
    cfg['draws'] = manifest
    return cfg,report,validation,top,freq,batches,rates


@torch.no_grad()
def encode(model,ids):
    values = []
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        x = torch.as_tensor(ids,device='cuda',dtype=torch.long)
        for block in x.reshape(-1,128).split(BATCH):
            values.append(model.full(block)[-1])
    return torch.cat(values)


def send(x,bits):
    packet = wire.pack(x,bits)
    assert torch.equal(wire.channel(x,bits),wire.unpack(packet,bits,x.device))
    return packet.reshape(-1,bits*128)


@torch.no_grad()
def decode(model,packets,bits,ids=None,alternate=False):
    assert packets.shape==(len(packets),128*bits) and packets.dtype==np.uint8
    x = wire.unpack(packets.reshape(-1,64*bits),bits,'cuda')
    pred,cost = [],[]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        for i,block in enumerate(x.split(BATCH)):
            logits = model.descend(block,4)[0]
            pred.append(logits.argmax(-1).reshape(-1,256))
            if ids is not None:
                truth = torch.as_tensor(ids[i*BATCH//2:(i+1)*BATCH//2],device='cuda').flatten()
                q = logits.flatten(0,1).double()
                if alternate:
                    z = q.logsumexp(-1)-q.gather(1,truth[:,None]).squeeze(1)
                else:
                    z = F.cross_entropy(q,truth,reduction='none')
                cost.append(z.reshape(-1,256)/math.log(2))
    chosen = torch.cat(pred).cpu().numpy().astype('<u2')
    return chosen,torch.cat(cost).cpu().numpy() if cost else None


def legacy(folder,name,ids,old=None):
    reader = subword_trits if name=='Hybrid' else dictionary_root
    # F319's hard code choices require the original GPU model for reproducibility.
    with torch.cuda.device(1 if name=='Learned' else 0):
        model = reader.fresh(folder/(name+'.pt'),name)
        return subword_dictionary.evaluate(model,ids.reshape(-1,64),prior=old)


def literals(ids,freq,out=None,verify=False):
    raw,sizes = wire.literal(ids,freq)
    if out:
        for k,b in raw.items():
            path = out/(k+'.bin')
            if verify:
                assert path.read_bytes()==b
            else:
                with path.open('xb') as f:
                    f.write(b)
            raw[k] = path.read_bytes()
    for restored in wire.restore(raw,len(ids),len(freq)).values():
        np.testing.assert_array_equal(restored,ids)
    return dict(bytes={k:len(b) for k,b in raw.items()},book=len(freq),sizes=sizes)


def validate(model,val):
    return decode(model,send(encode(model,val),3),3)[0]


def qualify(out,f257,f280,f319,f324,f343,cfg,report,top,freq,batches):
    assert len(np.unique(report,axis=0))==512
    material = literals(report,freq)
    print('Lossless sizes',material['bytes'],flush=True)
    stats = {}
    old_ids = panel(f257,'report')
    for name,folder in [('Hybrid',f280),('Learned',f319)]:
        previous = legacy(folder,name,old_ids)
        with np.load(folder/(name+'.npz')) as z:
            agreement = (previous['pred']==z['pred']).mean()
            assert agreement>=(1. if name=='Hybrid' else .99)
            stats[name] = float(agreement)
            print(name,'historical agreement',agreement,flush=True)
    batch = torch.as_tensor(batches[:BATCH],device='cuda',dtype=torch.long)
    initial = None
    for name,bits in ARMS.items():
        model = fresh(f324,bits)
        before = vector(model)
        if initial is None:
            initial = before
        assert torch.equal(before,initial)
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
            root = model.tree(batch)[-1]
        original = encode(model,batches[:BATCH].reshape(-1,256))
        same = wire.unpack(send(original,bits).reshape(-1,bits*64),bits,'cuda')
        assert torch.equal(root,same)
        if bits!=16:
            source = original.detach().requires_grad_(True)
            target = torch.randn_like(source)
            slope, = torch.autograd.grad((wire.channel(source,bits)*target).sum(),source)
            assert torch.equal(slope,target)
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
                logits,_ = model.descend(root,4)
                error = F.cross_entropy(logits.flatten(0,1).float(),batch.flatten())
            error.backward()
            for t in (model.levels,model.queries,model.positions):
                assert torch.isfinite(t.grad).all() and (t.grad.norm(dim=-1)>0).all()
        src = report.copy()
        values = encode(model,src)
        raw = send(values,bits)
        src.fill(0)
        check = audit.reference(values.cpu().numpy(),bits)
        np.testing.assert_array_equal(check,raw.reshape(-1,64*bits))
        if bits!=16:
            np.testing.assert_allclose(audit.inverse(check,bits),wire.unpack(check,bits,'cuda').cpu().numpy(),
                                       rtol=.00051,atol=1e-7)
        pred = decode(model,raw,bits)[0]
        donor = decode(model,np.roll(raw,256,axis=0),bits)[0]
        np.testing.assert_array_equal(donor,np.roll(pred,256,axis=0))
        assert np.any(pred!=donor)
        if bits==16:
            with np.load(f324/'Random.npz') as z:
                np.testing.assert_array_equal(report,z['ids'])
                np.testing.assert_array_equal(raw.reshape(-1,1024),z['wire4'])
                np.testing.assert_array_equal(pred,z['pred'][4,0])
        elif bits==4:
            with np.load(f343/'Random_512_128_4.npz') as z:
                np.testing.assert_array_equal(raw,z['wire'][:,:512])
                np.testing.assert_array_equal(pred,z['pred'][:,:256])
        stats[name] = [float((p==report).mean()) for p in (pred,donor)]
        print(name,'starting readback',stats[name],flush=True)
        model = fresh(f324,bits)
        step = Step(model,batch,objective)
        assert torch.equal(before,vector(model))
        assert step.opt.state and all(not v.any() for s in step.opt.state.values() for v in s.values())
        for rate in (0.,1e-5):
            diagnostic = step(batch,torch.tensor(rate,device='cuda'))
            assert diagnostic.shape==(8,) and torch.isfinite(diagnostic).all() and diagnostic[1]>0
            assert torch.equal(before,vector(model))==(rate==0.)
        del step,model
    count = int(np.isin(report,top).sum())
    counts = dict(streams=3,schedule=STEPS*8,report=512,common=count,tail=report.size-count,
                  types=len(np.unique(report)),reference=2,historical=2,donor=3,gradients=2,
                  wire=1024,lossless=512,update=3)
    cfg.update(initial=fingerprint(initial.cpu().numpy()),baseline=stats,literal_bytes=material['bytes'],
               observations=observations(SPEC,{k:(0,v) for k,v in counts.items()}))
    print('Qualification',counts,flush=True)
    write(out/'setup.json',cfg)


def stop(history,i,expired):
    if expired:
        return 'budget'
    if i==10000:
        test = [history[str(t)] for t in (5000,10000)]
        if max(q['acc'] for q in test)<.50 or max(q['acc']-q['donor'] for q in test)<.25:
            return 'weak'
    return 'complete'


def train(out,label,model,rows,rates,initial,val,finish):
    assert rows.shape==(STEPS*BATCH,128)
    batches = rows.reshape(STEPS,BATCH,128)
    rate = torch.as_tensor(rates,device='cuda')
    step = Step(model,batches[0],objective)
    assert fingerprint(vector(model).cpu().numpy())==initial
    trace = torch.empty((STEPS,8),device='cuda')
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
            expired = i<STEPS and (now>=finish or now-start>=1600)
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


def fits(out,f324,initial,batches,rates,val):
    result = {}
    finish = time.monotonic()+4800
    rows = torch.as_tensor(batches,device='cuda',dtype=torch.long)
    assert fingerprint(rows.cpu().numpy().astype('<u2'))==fingerprint(batches)
    for label,bits in ARMS.items():
        if time.monotonic()>=finish:
            break
        result[label] = train(out,label,fresh(f324,bits),rows,rates,initial,val,finish)
    return result


def evaluate(out,key,report,top,weights,verify,model=None,values=None,bits=None):
    path,raw = out/(key+'.npz'),out/(key+'.bin')
    old = None
    if verify:
        with np.load(path) as z:
            old = dict(z)
    if model is None:
        span,bits = 64,1.5
        record = legacy(weights.parent,key,report,old)
    else:
        span = 128
        packet = send(values,bits)
        if verify:
            np.testing.assert_array_equal(packet,old['wire'])
            packet = old['wire']
        pred,cost = decode(model,packet,bits,report,verify)
        donor = decode(model,np.roll(packet,len(packet)//2,0),bits)[0]
        np.testing.assert_array_equal(donor,np.roll(pred,len(pred)//2,0))
        record = dict(pred=pred,cost=cost,wire=packet,donor=donor,root=wire.pack(values,16))
    gap = None
    if verify:
        assert set(record)==set(old)
        for k,a in record.items():
            if k!='cost':
                np.testing.assert_array_equal(a,old[k])
        gap = float(np.max(np.abs(record['cost']-old['cost'])))
        assert gap<=1e-5 and raw.read_bytes()==old['wire'].tobytes()
        record = old
    else:
        with path.open('xb') as f:
            np.savez(f,**record)
        with raw.open('xb') as f:
            f.write(record['wire'].tobytes())
    pred = record['pred'].reshape(report.shape)
    hit = pred==report
    stats = fixed.measure(report,top,span,bits,pred,record['cost'].reshape(report.shape),
                          record['donor'].reshape(report.shape),record['wire'].reshape(len(report),-1))
    model_size = weights.stat().st_size
    stats.update(exact64=int(hit.reshape(-1,64).all(1).sum()),exact128=int(hit.reshape(-1,128).all(1).sum()),
                 weights=model_size,total=model_size+raw.stat().st_size)
    assert raw.stat().st_size==len(report)*stats['bytes']
    print(key,stats,flush=True)
    return stats,hit,gap


def decide(measures,training,hits):
    pairs = {}
    for a,b in [('Three3','Control3'),('Three3','Hybrid'),('Three3','Learned'),('Four4','Control4')]:
        if a in hits and b in hits:
            delta = hits[a].mean(1)-hits[b].mean(1)
            sample = np.random.default_rng(3571).integers(len(delta),size=(5000,len(delta)))
            pairs[a+'-'+b] = dict(estimate=float(delta.mean()),
                                  ci95=np.quantile(delta[sample].mean(1),[.025,.975]).tolist())
    if not all(training.get(k,{}).get('reason')=='complete' for k in ('Three','Control')):
        return dict(decision='inconclusive',paired=pairs)
    item = measures['Three3']
    checks = dict(accuracy=item['acc']>=.90,donor=item['acc']-item['shuffle']>=.30,
                  improves=pairs['Three3-Control3']['ci95'][0]>0)
    return dict(decision='success' if all(checks.values()) else 'negative',checks=checks,paired=pairs)


def run(mode,out,f257,f266,f280,f319,f324,f343):
    torch.set_float32_matmul_precision('highest')
    cfg,report,val,top,freq,batches,rates = inputs(f257,f266,f280,f319,f324,f343)
    if mode=='preflight':
        out.mkdir(parents=True,exist_ok=True)
        return qualify(out,f257,f280,f319,f324,f343,cfg,report,top,freq,batches)
    known = load(out/'setup.json')
    initial = known.pop('initial')
    expected = known.pop('literal_bytes')
    assert known.pop('baseline') and known.pop('observations') and known==cfg
    verify = mode=='verify'
    if verify:
        saved = load(out/'scores.json')
        training = saved['training']
    else:
        assert {p.name for p in out.iterdir()}=={'setup.json'}
        training = fits(out,f324,initial,batches,rates,val)
    literal = literals(report,freq,out,verify)
    assert literal['bytes']==expected
    errors,hits,arms = {},{},{}
    for label,fit in training.items():
        path = out/(label+'.pt')
        trace = out/(label+'-steps.npz')
        assert fit['weights']==digest(path) and fit['log']==digest(trace)
        model = fresh(f324,ARMS[label])
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        with np.load(trace) as z:
            np.testing.assert_array_equal(validate(model,val),z[str(fit['steps'])])
        values = encode(model,report)
        for bits in (3,4,16):
            key = label+str(bits)
            arms[key],hits[key],errors[key] = evaluate(out,key,report,top,path,verify,model,values,bits)
    for key,folder in [('Hybrid',f280),('Learned',f319)]:
        weights = folder/(key+'.pt')
        arms[key],hits[key],errors[key] = evaluate(out,key,report,top,weights,verify)
    paths = [out/(k+'.npz') for k in arms]+list(out.glob('*.bin'))
    raw = {p.name:digest(p) for p in paths}
    result = dict(setup=digest(out/'setup.json'),training=training,arms=arms,raw=raw,literal=literal,
                  **decide(arms,training,hits))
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
