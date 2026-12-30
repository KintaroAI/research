"""F280. Two hard root channels between one and two bits per coordinate."""
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

import audit280 as metrics
import subword_binary as binary
import trit_wire as wire
from subword_common import (Step, bind, digest, fingerprint, load, observations, stream, vector, write)
from subword_precision import pack as fp_pack, decode as fp_decode
from subword_recursion import panel
from subword_tree import BATCH, Tree, objective

SPEC = metrics.SPEC


class Compact(Tree):
    def __init__(self,name):
        super().__init__('Mean')
        self.policy = name

    def tree(self,ids):
        levels = super().tree(ids)
        levels[-1] = wire.channel(levels[-1],self.policy)
        return levels


def fresh(path,name):
    model = Compact(name)
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return model.cuda()


@torch.no_grad()
def transmit(x,name):
    packet = wire.pack(x,name)
    np.testing.assert_array_equal(packet,metrics.pack_reference(x.cpu().numpy(),name))
    y = wire.unpack(packet,name,x.device)
    assert y.any(-1).all() and torch.equal(y,torch.cat([wire.channel(v,name) for v in x.split(BATCH)]))
    np.testing.assert_array_equal(y.cpu().numpy(),metrics.unpack_reference(packet,name))
    return packet


@torch.no_grad()
def decode(model,packet,targets=None,replay=False):
    """The two compact fields are the only input. Targets enter after the last logit."""
    if replay:
        x = torch.as_tensor(metrics.unpack_reference(packet,model.policy),device='cuda')
    else:
        x = wire.unpack(packet,model.policy,'cuda')
    preds,costs = [],[]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        for i,chunk in enumerate(x.split(BATCH)):
            logits = model.descend(chunk,3)[0]
            preds.append(logits.argmax(-1).reshape(-1,64))
            if targets is not None:
                ids = torch.as_tensor(targets[i*BATCH:(i+1)*BATCH],device='cuda').flatten()
                z = logits.flatten(0,1).double()
                if replay:
                    cost = z.logsumexp(-1)-z.gather(1,ids[:,None]).squeeze(-1)
                else:
                    cost = F.cross_entropy(z,ids,reduction='none')
                costs.append(cost.reshape(-1,64)/math.log(2))
    return (torch.cat(preds).cpu().numpy().astype('<u2'),
            torch.cat(costs).cpu().numpy() if costs else None)


def evaluate(model,ids,quick=False,prior=None):
    name = model.policy
    x,leaves = binary.encode(model,ids)
    packet = transmit(x,name)
    if prior is not None:
        np.testing.assert_array_equal(prior['wire'],packet)
        packet = prior['wire']
    replay = prior is not None
    p,c = decode(model,packet,None if quick else ids,replay)
    donor = decode(model,np.roll(packet,len(packet)//2,axis=0),replay=replay)[0]
    np.testing.assert_array_equal(donor,np.roll(p,len(p)//2,axis=0))
    if quick:
        return dict(acc=float((p==ids).mean()),leaf=float((leaves==ids).mean()),
                    donor=float((donor==ids).mean()))
    swapped = np.stack([wire.swap(packet,name,j) for j in (0,1)])
    both = np.stack([decode(model,q,replay=replay)[0] for q in swapped])
    # Separate unconstrained diagnostic. No decoder above receives this payload.
    fp = fp_pack(x,16)
    clean = fp_decode(model,fp,16,'root')[0]
    return dict(root=fp,wire=packet,leaf=leaves,unconstrained=clean,pred=p,
                cost=c,donor=donor,swapped=swapped,replaced=both)


def probe(path,name,val):
    from test_subword_trits import edge
    edge(name,'cuda')
    model = fresh(path,name)
    source = val.cpu().numpy().copy()
    raw,_ = binary.encode(model,source)
    packet = transmit(raw,name)
    with torch.no_grad(),sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        assert torch.equal(model.tree(val)[-1],wire.unpack(packet,name,'cuda'))
    raw.zero_()
    source.fill(0)
    p = decode(model,packet)[0]
    roll = np.roll(packet,BATCH//2,axis=0)
    np.testing.assert_array_equal(decode(model,roll,replay=True)[0],np.roll(p,BATCH//2,axis=0))
    for j in (0,1):
        q = wire.swap(packet,name,j)
        assert not np.array_equal(packet,q)
        np.testing.assert_array_equal(wire.swap(q,name,j),packet)
        np.testing.assert_array_equal(wire.swap(q,name,1-j),roll)
        np.testing.assert_array_equal(decode(model,q)[0],decode(model,q,replay=True)[0])
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        levels = Tree.tree(model,val)
        hard = wire.channel(levels[-1],name)
        assert torch.equal(hard,wire.unpack(packet,name,'cuda'))
        for y in [*levels,hard]:
            y.retain_grad()
        logits = model.descend(hard,3)[0]
        loss = F.cross_entropy(logits.flatten(0,1),val.flatten())
    loss.backward()
    assert all(y.grad.norm(dim=-1).min()>0 for y in levels)
    assert torch.equal(hard.grad,levels[-1].grad) and model.queries.grad.norm()>0
    # The optimizer test uses a fresh disposable copy.
    model = fresh(path,name)
    start = vector(model)
    step = Step(model,val,objective)
    assert torch.equal(start,vector(model))
    assert step.opt.state and all(not v.any() for s in step.opt.state.values() for v in s.values())
    for rate in (0.,1e-5):
        stats = step(val,torch.tensor(rate,device='cuda'))
        assert torch.isfinite(stats).all() and stats[1]>0
        assert torch.equal(start,vector(model))==(rate==0.)


def preflight(out,setup,f263,ids,val,ref):
    model = fresh(f263/'Mean.pt','Trit')
    x,_ = binary.encode(model,ids)
    fp = fp_pack(x,16)
    original = np.load(f263/'Mean.npz')
    np.testing.assert_array_equal(fp,original['wire3'])
    np.testing.assert_array_equal(fp_decode(model,fp,16,'root')[0],original['pred'][3,0])
    for name in wire.SIZES:
        probe(f263/'Mean.pt',name,torch.tensor(val[:BATCH],device='cuda'))
    n = dict(prior=2,reference=2048,donor=2,slots=4,gradient=2,wire=2,edge=2,updates=4)
    setup.update(observations=observations(SPEC,{k:(0,v) for k,v in n.items()}),baseline=ref)
    write(out/'setup.json',setup)
    print('F263 reference',ref)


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
                 'test_subword_trits','audit280'])
    assert '4090' in setup['device'] and wire.SIZES==metrics.ARMS
    source = stream(f257,'train')
    starts,lr,_ = binary.schedule('Sign',len(source))
    setup.update(starts=fingerprint(starts),f263=digest(f263/'verified.json'),
                 f270=digest(f270/'verified.json'))
    ids,val = panel(f257,'report'),panel(f257,'validation')
    ref,wins = metrics.controls(f263,f270,setup,ids,starts)
    out.mkdir(exist_ok=True,parents=True)
    if mode=='preflight':
        return preflight(out,setup,f263,ids,val,ref)
    known = load(out/'setup.json')
    assert known.pop('observations') and known.pop('baseline')==ref and known==setup
    assert mode in ('run','verify')
    prior = load(out/'scores.json') if mode=='verify' else None
    if not prior:
        assert not list(out.glob('*.pt')) and not list(out.glob('*.npz'))
        rows = torch.tensor(np.asarray(source),device='cuda',dtype=torch.int32).unfold(0,64,1)
    result = dict(setup=digest(out/'setup.json'),reference=ref,arms={},frozen={},updates={},raw={})
    errors = {}
    for name in wire.SIZES:
        for group,label in [('frozen','Frozen'+name),('arms',name)]:
            if group=='frozen':
                model = fresh(f263/'Mean.pt',name)
            elif prior:
                info = result['updates'][name] = prior['updates'][name]
                metrics.check_steps(out,name,info,starts)
                model = fresh(out/(name+'.pt'),name)
            else:
                model = fresh(f263/'Mean.pt',name)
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
            if group=='frozen':
                original = np.load(f263/'Mean.npz')
                np.testing.assert_array_equal(raw['root'],original['wire3'])
                np.testing.assert_array_equal(raw['unconstrained'],original['pred'][3,0])
            result['raw'][label] = digest(path)
            if group=='arms':
                result['updates'][name]['raw'] = result['raw'][label]
            a = result[group][name] = metrics.measure(ids,raw,name)
            wins[label] = (raw['pred']==ids).mean(1)
            print(label,'report',a['acc'],a['exact'])
            del model,raw
    passed = [k for k in wire.SIZES if metrics.passes(result['arms'][k],ref)]
    result.update(passed=passed,decision='success' if passed else 'negative',paired=metrics.paired(wins))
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
