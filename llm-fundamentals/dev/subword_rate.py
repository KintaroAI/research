"""F264. Grouped discrete slots with the same dictionary parameter count."""
from pathlib import Path
import math
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

from subword_bits import Discrete, divergence
from subword_codec import BATCH, objective, pack, unpack, unit
from subword_common import HERE, Step, bind, digest, fingerprint, load, observations, stream, vector, write
from subword_model import FIRST, WIDTH
from subword_slots import panel, schedule, collapsed
import subword_events as events
from subword_events_run import padded

SPEC = HERE.parent/'tasks/00252-subword-rate.json'
NAMES = ('G1','G2','G4')


def serialize(codes):
    assert codes.ndim==3 and codes.shape[1]==2
    return pack(codes.transpose(0,2,1).reshape(-1,2)).reshape(len(codes),-1)


def deserialize(raw,device):
    assert raw.shape[1] in (3,6,12)
    x = unpack(raw.reshape(-1,3)).reshape(len(raw),-1,2).transpose(0,2,1)
    return torch.tensor(x,device=device)


class Grouped(Discrete):
    def __init__(self,groups):
        super().__init__('Spread')
        assert groups in (1,2,4)
        self.groups = groups
        self.register_buffer('g',torch.arange(groups),persistent=False)

    def chunks(self):
        g = self.groups
        return unit(self.base.table.weight[FIRST:].reshape(-1,g,WIDTH//g))

    def values(self,ids):
        if self.groups==1:
            return super().values(ids[...,0])
        return self.chunks()[ids,self.g].flatten(-2)/math.sqrt(self.groups)

    def quantize(self,h):
        g = self.groups
        if g==1:
            ids,q,loss = super().quantize(h)
            return ids.unsqueeze(-1),q,loss
        with torch.autocast(h.device.type,enabled=False):
            table = self.chunks()
            z = unit(h.reshape(-1,g,WIDTH//g))
            cosine = torch.bmm(z.transpose(0,1),table.permute(1,2,0))
            scores = cosine.permute(1,0,2).reshape(len(h),2,g,4096)
            ids = scores.argmax(-1)
            q = table[ids,self.g].flatten(-2)/math.sqrt(g)
            cost = .1*divergence(scores/math.sqrt(g))
            return ids,q+(h-h.detach()),cost


def fresh(name):
    torch.manual_seed(2591)
    return Grouped(int(name[1:])).cuda()


@torch.no_grad()
def send(model,ids):
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda',dtype=torch.bfloat16):
        x = torch.as_tensor(padded(ids),device='cuda')
        full = torch.cat([model.encode(batch) for batch in x.split(BATCH)])
    return serialize(full[:ids.size//8].cpu().numpy())


@torch.no_grad()
def read(model,raw,ids=None,replay=False):
    """Score targets only after decoding each payload in isolation."""
    values,costs,pred = [],[],[]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda',dtype=torch.bfloat16):
        wire = np.pad(raw,((0,-len(raw)%BATCH),(0,0)))
        code = deserialize(wire,'cuda')
        for i,x in enumerate(code.split(BATCH)):
            q = model.values(x)
            z = model.read(q)
            values.append(q)
            pred.append(z.argmax(-1))
            if ids is not None:
                y = torch.as_tensor(ids[i*BATCH:(i+1)*BATCH],device='cuda').flatten()
                t = z.flatten(0,1).double()
                if replay:
                    cost = t.logsumexp(-1)-t.gather(-1,y[:,None]).squeeze(-1)
                else:
                    cost = F.cross_entropy(t,y,reduction='none')
                costs.append(cost.view(-1,8)/math.log(2))
    return (torch.cat(values)[:len(raw)].cpu().numpy(),torch.cat(pred)[:len(raw)].cpu().numpy(),
            torch.cat(costs).cpu().numpy() if costs else None)


def check(model,xy):
    ids = torch.as_tensor(xy,device='cuda')
    with torch.no_grad(),sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda',dtype=torch.bfloat16):
        all_ids = (torch.arange(4096,device='cuda')[:,None,None]+torch.arange(2*model.groups,device='cuda')
                   .reshape(1,2,model.groups)*197)%4096
        assert torch.equal(deserialize(serialize(all_ids.cpu().numpy()),'cuda'),all_ids)
        z = ids[:BATCH].clone()
        c,q,_ = model.quantize(model.requests(z))
        assert torch.equal(model.values(c),q)
        raw = serialize(c.cpu().numpy())
        before = model(z)[0].argmax(-1)
        z.zero_()
        assert torch.equal(before,model.decode(deserialize(raw,'cuda')).argmax(-1))
    init = vector(model)
    step = Step(model,ids[:BATCH],objective)
    assert torch.equal(vector(model),init)
    for rate,batch in zip([0.,.00005],ids.split(BATCH),strict=True):
        y = step(batch,torch.tensor(rate,device='cuda'))
        assert torch.isfinite(y).all() and y[1]>0
        assert torch.equal(vector(model),init)==(rate==0)
    grad = model.base.table.weight.grad
    assert grad[FIRST:].view(4096,model.groups,-1).abs().sum((0,2)).min()>0
    assert grad[FIRST-2:FIRST].norm(dim=-1).min()>0 and model.positions.grad.norm()>0
    return fingerprint(init.cpu().numpy()),init.numel()


def preflight(out,setup,f257,f262,panels):
    setup['controls'] = {k:events.qualify(v) for k,v in panels.items()}
    val = panel(f257,'validation')[:2*BATCH]
    tests = [check(fresh(n),val) for n in NAMES]
    assert len(set(tests))==1
    setup['initial'],setup['parameters'] = tests[0]
    ref = fresh('G1')
    ref.load_state_dict(torch.load(f262/'Spread.pt',map_location='cpu',weights_only=True))
    with np.load(f262/'Spread.npz') as old:
        bits = send(ref,old['ids'][:BATCH])
        assert np.array_equal(bits,old['wire'][:BATCH])
        assert np.array_equal(read(ref,bits)[1],old['pred'][0,:BATCH])
    v = dict(prior=1,reference=256,wire=4096,oracle=2,isolation=3,equal=3,gradients=3,updates=6)
    setup['observations'] = observations(SPEC,{k:(0,n) for k,n in v.items()})
    write(out/'setup.json',setup)
    print(setup['parameters'],setup['observations'])


def validate(model,val):
    raw = send(model,val)
    _,counts = np.unique(raw,axis=0,return_counts=True)
    own = read(model,raw)[1]
    alt = read(model,np.roll(raw,len(val)//2,axis=0))[1]
    return dict(acc=float((own==val).mean()),shuffle=float((alt==val).mean()),
                top=float(counts.max()/len(val)),pairs=len(counts))


def stop(i,h):
    if i==5000:
        return collapsed(h['2000']) and collapsed(h['5000'])
    if i==10000:
        return all(h[k]['acc']-h[k]['shuffle']<.10 for k in ('5000','10000'))
    return False


def train(out,name,model,ids,val,starts,rates):
    indices = torch.as_tensor(starts,device='cuda')
    lr = torch.as_tensor(rates,device='cuda')
    batch = lambda i: ids[indices[i]].long()
    step = Step(model,batch(0),objective)
    log = torch.empty(len(lr),4,device='cuda')
    history = {}
    torch.cuda.synchronize()
    start = time.monotonic()
    for i in range(len(lr)+1):
        if i:
            log[i-1].copy_(step(batch(i-1),lr[i-1]))
        if i and i%100==0:
            assert torch.isfinite(log[i-100:i]).all()
        if i in (0,500,2000,5000,10000,20000,30000,40000):
            history[str(i)] = validate(model,val)
            print(name,i,history[str(i)],time.monotonic()-start)
            if stop(i,history):
                break
    elapsed = time.monotonic()-start
    path = out/(name+'.pt')
    torch.save(model.state_dict(),path)
    logpath = out/(name+'-updates.npz')
    np.savez_compressed(logpath,starts=starts[:i],rates=rates[:i],log=log[:i].cpu().numpy())
    return dict(steps=i,seconds=elapsed,history=history,log=digest(logpath),
                parameters=vector(model).numel(),weights=digest(path))


def report(model,ids,prior=None):
    raw = send(model,ids)
    if prior:
        np.testing.assert_array_equal(raw,prior['wire'])
        raw = prior['wire']
    vec,p,z = read(model,raw,ids,prior is not None)
    codes = deserialize(raw,'cpu').numpy().astype('<u2')
    other = np.roll(codes,len(codes)//2,axis=0)
    first,second = other.copy(),other.copy()
    first[:,1] = codes[:,1]
    second[:,0] = codes[:,0]
    preds,costs = [p],[z]
    for variant in (other,first,second,codes[:,::-1]):
        _,y,loss = read(model,serialize(variant),ids,prior is not None)
        preds.append(y)
        costs.append(loss)
    return dict(ids=ids,vectors=vec,wire=raw,codes=codes,
                pred=np.stack(preds).astype('<u2'),loss=np.stack(costs))


def transfer(model,ev,val,prior=None):
    shape = ev.ids.shape[:-1]
    center = read(model,send(model,val))[0].mean(axis=0,dtype='f8')
    raw = send(model,ev.ids)
    if prior:
        np.testing.assert_array_equal(raw,prior['wire'])
        raw = prior['wire']
    vectors,y,_ = read(model,raw)
    codes = deserialize(raw,'cpu').numpy().reshape(*shape,2,model.groups)
    return dict(center=center,wire=raw,vectors=vectors.reshape(*shape,2,-1),
                decoded=y.reshape(*shape,8),codes=codes)


def run(out,f257,ev,replay):
    import audit264
    train_ids = stream(f257,'train')
    val,ids = panel(f257,'validation'),panel(f257,'report')
    if replay:
        old = load(out/'scores.json')
    else:
        rows = torch.tensor(np.asarray(train_ids),device='cuda',dtype=torch.int32).unfold(0,8,1)
        starts,rates = schedule(len(train_ids),40000,2591)
    arms,updates,scores,errs = {},{},{},{}
    for name in NAMES:
        a,b = out/(name+'.npz'),out/(name+'-event.npz')
        model = fresh(name)
        prior,held = None,None
        if replay:
            info = old['updates'][name]
            assert digest(a)==info['raw'] and digest(b)==info['event']
            path = out/(name+'.pt')
            assert digest(path)==info['weights']
            model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            prior,held = dict(np.load(a)),dict(np.load(b))
        else:
            info = train(out,name,model,rows,val,starts,rates)
        raw = report(model,ids,prior)
        probe = transfer(model,ev,val,held)
        if replay:
            for actual,saved in [(raw,prior),(probe,held)]:
                for k,v in actual.items():
                    if k!='loss':
                        np.testing.assert_array_equal(v,saved[k])
            errs[name] = float(abs(raw['loss']-prior['loss']).max())
            assert errs[name]<=1e-5
            raw = prior
        else:
            np.savez(a,**raw)
            np.savez(b,**probe)
            info.update(raw=digest(a),event=digest(b))
        arms[name] = audit264.measure(raw)
        scores[name] = events.score(ev,probe['vectors'],probe['decoded'],center=probe['center'])
        updates[name] = info
        print(name,arms[name]['clean'],scores[name]['direct']['event'])
        del model,raw,prior,probe,held
    result = dict(setup=digest(out/'setup.json'),arms=arms,updates=updates,events=scores,
                  decision=audit264.decision(arms))
    if replay:
        assert old==result
        write(out/'agreement.json',errs)
        write(out/'verified.json',result)
    else:
        write(out/'scores.json',result)
    print(result['decision'])


def main(mode,out,f257,f262,cache):
    modules = ['subword_bits','subword_slots','subword_codec','subword_events','subword_events_run',
               'subword_rate','audit259','audit260','audit264','test_subword_rate']
    setup = bind(f257,SPEC,modules)
    assert '3090' in setup['device']
    record = load(f262/'verified.json')
    assert record==load(f262/'scores.json') and record['decision']=='success'
    assert record['setup']==digest(f262/'setup.json')
    prev = load(f262/'setup.json')
    assert prev['f257']==setup['f257']
    for k in ('subword_model','subword_bits','subword_codec','subword_slots'):
        assert prev['code'][k]==setup['code'][k]
    info = record['updates']['Spread']
    assert info['weights']==digest(f262/'Spread.pt') and info['raw']==digest(f262/'Spread.npz')
    panels = events.build(f257,cache)
    setup.update(f262=digest(f262/'verified.json'),panels={k:p.audit for k,p in panels.items()})
    out.mkdir(exist_ok=True,parents=True)
    if mode=='preflight':
        return preflight(out,setup,f257,f262,panels)
    prior = load(out/'setup.json')
    for k in ('controls','initial','parameters','observations'):
        assert prior.pop(k)
    assert prior==setup
    assert mode in ('run','verify')
    if mode=='run':
        assert not list(out.glob('*.pt'))
    run(out,f257,panels['report'],mode=='verify')


if __name__=='__main__':
    assert __debug__
    main(sys.argv[1],*map(Path,sys.argv[2:]))
