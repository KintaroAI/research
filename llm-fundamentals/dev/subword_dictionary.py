"""F291. Fixed rounding, frozen and trainable 12-bit symbols at 96 bytes."""
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend

import audit280
import audit291 as metrics
import dictionary_root as root
import subword_binary as binary
import subword_trits as hybrid
from subword_common import Step,bind,digest,fingerprint,load,observations,stream,vector,write
from subword_model import FIRST
from subword_precision import pack,decode
from subword_recursion import panel
from subword_tree import BATCH,Tree,objective

SPEC = metrics.SPEC


@torch.no_grad()
def transmit(model,x):
    table = model.chunks()
    chosen = torch.cat([root.choose(v,table) for v in x.split(BATCH)])
    packet = root.serialize(chosen.cpu().numpy())
    np.testing.assert_array_equal(chosen.cpu().numpy(),metrics.unpack(packet))
    return packet


@torch.no_grad()
def evaluate(model,ids,quick=False,prior=None):
    if model.policy=='Hybrid':
        return hybrid.evaluate(model,ids,quick,prior)
    x,leaves = binary.encode(model,ids)
    packet = transmit(model,x)
    if prior is not None:
        np.testing.assert_array_equal(packet,prior['wire'])
        packet = prior['wire']
    table = model.chunks()
    def receive(raw):
        code = (root.parse if prior is None else metrics.unpack)(raw)
        return pack(model.lookup(table,torch.as_tensor(code,device='cuda')),16)
    received = receive(packet)
    np.testing.assert_array_equal(received,pack(torch.cat([model.convert(v) for v in x.split(BATCH)]),16))
    p,c = decode(model,received,16,'root',None if quick else ids,prior is not None)
    donor = decode(model,receive(np.roll(packet,len(packet)//2,axis=0)),16,'root')[0]
    np.testing.assert_array_equal(donor,np.roll(p,len(p)//2,axis=0))
    if quick:
        return dict(acc=float((ids==p).mean()),leaf=float((ids==leaves).mean()),
                    donor=float((ids==donor).mean()))
    swapped = np.stack([root.replace(packet,j) for j in (0,1)])
    both = np.stack([decode(model,receive(w),16,'root')[0] for w in swapped])
    fp = pack(x,16)
    clean = decode(model,fp,16,'root')[0]
    return dict(root=fp,wire=packet,leaf=leaves,unconstrained=clean,pred=p,
                cost=c,donor=donor,swapped=swapped,replaced=both,
                table=table.cpu().numpy(),received=received)


def check(model,val):
    ids = torch.as_tensor(val[:BATCH],device='cuda')
    assert model.policy in ('Learned','Fixed')
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        levels = Tree.tree(model,ids)
        y = model.convert(levels[-1])
        for x in [*levels,y]:
            x.retain_grad()
        loss = F.cross_entropy(model.descend(y,3)[0].flatten(0,1),ids.flatten())
    loss.backward()
    assert all(x.grad.norm(dim=-1).min()>0 for x in levels) and torch.equal(levels[-1].grad,y.grad)
    grad = model.base.table.weight.grad[FIRST:]
    assert grad.isfinite().all() and bool(grad.abs().max()>0)==(model.policy=='Learned')
    abc = transmit(model,levels[-1])
    xx = model.lookup(model.chunks(),torch.as_tensor(metrics.unpack(abc),device='cuda'))
    assert torch.equal(xx,y) and model.queries.grad.norm()>0
    # The autograd check above owns default-stream gradient accumulators.
    # Use an independent copy for the CUDA graph, as for the scalar control.
    clone = root.Dictionary(model.policy)
    clone.load_state_dict(model.state_dict())
    model = clone.cuda()
    start = vector(model)
    step = Step(model,ids,objective)
    assert torch.equal(start,vector(model))
    assert all(not v.any() for state in step.opt.state.values() for v in state.values())
    table = model.chunks().detach().clone()
    for rate in [0.,1e-5]:
        stats = step(ids,torch.tensor(rate,device='cuda'))
        assert torch.isfinite(stats).all() and stats[1]>0
        assert torch.equal(start,vector(model))==(rate==0.)
        assert torch.equal(table,model.chunks())==(rate==0. or model.policy=='Fixed')


@torch.no_grad()
def wire_control(model,ids):
    x,_ = binary.encode(model,ids)
    packet = transmit(model,x)
    x.zero_()
    ids.fill(0)
    def read(w):
        codes = torch.as_tensor(metrics.unpack(w),device='cuda')
        values = model.lookup(model.chunks(),codes)
        return decode(model,pack(values,16),16,'root')[0]
    initial = read(packet)
    changed = []
    for j in (0,1):
        alt = root.replace(packet,j)
        assert not np.array_equal(alt,packet)
        np.testing.assert_array_equal(root.replace(alt,j),packet)
        np.testing.assert_array_equal(root.replace(alt,1-j),np.roll(packet,len(ids)//2,0))
        changed.append(read(alt))
    np.testing.assert_array_equal(read(np.roll(packet,len(ids)//2,0)),np.roll(initial,len(ids)//2,0))
    return [packet,initial,*changed]


def preflight(out,setup,f263,ids,val):
    from test_subword_dictionary import boundaries
    boundaries('cuda')
    original = np.load(f263/'Mean.npz')
    clean = binary.fresh(f263/'Mean.pt',1)
    xx = pack(binary.encode(clean,ids)[0],16)
    base = decode(clean,xx,16,'root')[0]
    setup['match'] = float((base==original['pred'][3,0]).mean())
    assert setup['match']>=.99
    previous = None
    for name in root.ARMS:
        model = root.fresh(f263/'Mean.pt',name)
        raw = pack(binary.encode(model,ids)[0],16)
        np.testing.assert_array_equal(raw,xx)
        np.testing.assert_array_equal(decode(model,raw,16,'root')[0],base)
        if name=='Hybrid':
            hybrid.probe(f263/'Mean.pt',name,torch.as_tensor(val[:BATCH],device='cuda'))
        else:
            tests = wire_control(model,val.copy())
            if previous is not None:
                for left,right in zip(previous,tests,strict=True):
                    np.testing.assert_array_equal(left,right)
            previous = tests
            check(model,val)
    n = dict(archive=2048,order=40000,initial=2,indices=4096,isolation=3,swap=6,
             wire=3,gradient=3,updates=6)
    setup.update(observations=observations(SPEC,{k:(0,v) for k,v in n.items()}))
    print('F263 cross-device agreement',setup['match'])
    write(out/'setup.json',setup)


def train(out,model,rows,val,starts,lr):
    name = model.policy
    ix,rates = [torch.as_tensor(a,device='cuda') for a in (starts,lr)]
    step = Step(model,rows[ix[0]].long(),objective)
    history = {}
    log = torch.empty((40000,7),device='cuda')
    t0 = time.monotonic()
    for i in range(40001):
        if i:
            log[i-1].copy_(step(rows[ix[i-1]].long(),rates[i-1]))
        if i and i%100==0:
            assert torch.isfinite(log[i-100:i]).all()
            if i%1000==0:
                print(name,i,float(log[i-100:i,0].mean()),'elapsed',time.monotonic()-t0)
        if i in binary.CHECKS:
            history[str(i)] = evaluate(model,val,quick=True)
            print(name,i,history[str(i)])
    path = out/(name+'.pt')
    torch.save(model.state_dict(),path)
    record = out/(name+'-updates.npz')
    np.savez(record,starts=starts,rates=lr,log=log.cpu().numpy())
    return dict(history=history,steps=i,seconds=time.monotonic()-t0,
                weights=digest(path),log=digest(record))


def main(mode,out,f257,f263,f270):
    setup = bind(f257,SPEC,['subword_codec','subword_tree','subword_recursion','subword_precision',
                 'audit266','audit270','subword_binary','trit_wire','subword_trits',
                 'test_subword_trits','audit280','dictionary_root','subword_dictionary',
                 'audit291','test_subword_dictionary'])
    assert '3090' in setup['device'] and torch.get_float32_matmul_precision()=='highest'
    source = stream(f257,'train')
    starts,lr,_ = binary.schedule('Sign',len(source))
    setup.update(starts=fingerprint(starts),f263=digest(f263/'verified.json'),
                 f270=digest(f270/'verified.json'))
    ids,val = panel(f257,'report'),panel(f257,'validation')
    ref,wins = audit280.controls(f263,f270,setup,ids,starts)
    out.mkdir(exist_ok=True,parents=True)
    if mode=='preflight':
        return preflight(out,setup,f263,ids,val)
    known = load(out/'setup.json')
    assert known.pop('observations') and known.pop('match')>=.99 and known==setup
    assert mode in ('run','verify')
    prior = load(out/'scores.json') if mode=='verify' else None
    if not prior:
        assert not list(out.glob('*.pt')) and not list(out.glob('*.npz'))
        rows = torch.tensor(np.asarray(source),device='cuda',dtype=torch.int32).unfold(0,64,1)
    result = dict(setup=digest(out/'setup.json'),reference=ref,arms={},frozen={},updates={},raw={})
    errors = {}
    for name in root.ARMS:
        for group,label in [('frozen','Frozen'+name),('arms',name)]:
            if group=='frozen':
                model = root.fresh(f263/'Mean.pt',name)
            elif prior:
                info = result['updates'][name] = prior['updates'][name]
                audit280.check_steps(out,name,info,starts)
                model = root.fresh(out/(name+'.pt'),name)
            else:
                model = root.fresh(f263/'Mean.pt',name)
                result['updates'][name] = train(out,model,rows,val,starts,lr)
            path = out/(label+'.npz')
            if prior:
                assert digest(path)==prior['raw'][label]
                raw = dict(np.load(path))
                replay = evaluate(model,ids,prior=raw)
                for k in replay:
                    if k!='cost':
                        np.testing.assert_array_equal(raw[k],replay[k])
                errors[label] = float(np.abs(raw['cost']-replay['cost']).max())
                assert errors[label]<=1e-5
            else:
                raw = evaluate(model,ids)
                np.savez(path,**raw)
            result['raw'][label] = digest(path)
            if group=='arms':
                result['updates'][name]['raw'] = result['raw'][label]
            a = result[group][name] = metrics.measure(ids,raw,name)
            wins[label] = (raw['pred']==ids).mean(1)
            print(label,'report',a['acc'],a['exact'])
            del model,raw
    result['paired'] = metrics.effects(wins)
    passed = metrics.success(result['arms']['Learned'],result['paired']['Learned'])
    result['decision'] = 'success' if passed else 'negative'
    if prior:
        assert result==prior
        write(out/'agreement.json',errors)
        write(out/'verified.json',result)
    else:
        write(out/'scores.json',result)
    print(result['decision'],passed)


if __name__=='__main__':
    assert __debug__
    main(sys.argv[1],*map(Path,sys.argv[2:]))
