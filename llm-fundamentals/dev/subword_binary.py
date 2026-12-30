"""F270. Continue Mean with an actual small serialized root and FP16 intermediate edges."""
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

import audit270 as metrics
from audit266 import pack_reference
from subword_common import (HERE, Step, bind, cosine, digest, fingerprint, load,
                            observations, stream, vector, write)
from subword_codec import unit
from subword_tree import Tree, BATCH, objective
from subword_recursion import panel
from subword_precision import pack, unpack, decode, check_inverse

SPEC = HERE.parent/'tasks/00258-subword-binary.json'
ARMS = dict(Sign=1,Ramp=1,Two=2)
CHECKS = (0,500,2000,5000,10000,15000,20000,30000,40000)


def schedule(name,n):
    indices = np.random.default_rng(2701).integers(n-63,size=(40000,BATCH))
    alpha = np.ones(40000,dtype='f4')
    if name!='Sign':
        alpha[:10000] = np.arange(1,10001)/10000
    return indices,cosine(40000,1000,.00015),alpha


def discrete(x,bits):
    if bits==1:
        return ((x>=0).float()*2-1)/16
    assert bits==2
    v = (x.double()*(16/1.5)).clamp(-1,1)
    codes = torch.floor((v+1)*1.5+.5).float()
    return unit((codes*2-3)/32).half().float()


def channel(x,bits,alpha):
    # Exact forward even after the subtraction. Straight-through only at the root.
    y = torch.lerp(x.detach(),discrete(x.detach(),bits),alpha)
    return y+(x-x.detach())


class Binary(Tree):
    def __init__(self,bits):
        super().__init__('Mean')
        self.bits = bits
        self.register_buffer('alpha',torch.tensor(1.),persistent=False)

    def tree(self,ids):
        levels = super().tree(ids)
        levels[-1] = channel(levels[-1],self.bits,self.alpha)
        return levels


def fresh(file,bits):
    model = Binary(bits)
    model.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
    return model.cuda()


@torch.no_grad()
def encode(model,ids):
    roots,leaves = [],[]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        for source in torch.tensor(ids,device='cuda').split(BATCH):
            x = Tree.tree(model,source)
            roots.append(x[-1])
            leaves.append(model.read(x[0]).argmax(-1).reshape(-1,64))
    return torch.cat(roots),torch.cat(leaves).cpu().numpy().astype('<u2')


@torch.no_grad()
def transmit(model,x):
    wire = pack(x,model.bits)
    np.testing.assert_array_equal(pack_reference(x.cpu().numpy(),model.bits),wire)
    # Expansion always uses the same inference batch size as training.
    y = torch.cat([unpack(r,model.bits,x.device) for r in np.split(wire,len(wire)//BATCH)])
    check_inverse(wire,model.bits,y)
    z = torch.cat([discrete(r,model.bits) for r in x.split(BATCH)])
    assert torch.equal(y,z)
    return wire


def swap(wire,slot):
    sections = wire.reshape(len(wire),2,-1).copy()
    sections[:,slot] = np.roll(sections[:,slot],len(wire)//2,axis=0)
    return sections.reshape(wire.shape)


def evaluate(model,ids,prior=None,quick=False):
    x,leaves = encode(model,ids)
    wire = transmit(model,x)
    if prior:
        np.testing.assert_array_equal(prior['wire'],wire)
        wire = prior['wire']
    b = model.bits
    p,c = decode(model,wire,b,'root',None if quick else ids,alternate=bool(prior))
    donor = decode(model,np.roll(wire,len(ids)//2,axis=0),b,'root')[0]
    np.testing.assert_array_equal(donor,np.roll(p,len(ids)//2,axis=0))
    if quick:
        return dict(acc=float((p==ids).mean()),leaf=float((leaves==ids).mean()),
                    donor=float((donor==ids).mean()))
    fp = pack(x,16)
    clean = decode(model,fp,16,'root')[0]
    both = np.stack([decode(model,swap(wire,j),b,'root')[0] for j in range(2)])
    return dict(root=fp,wire=wire,leaf=leaves,unconstrained=clean,pred=p,
                cost=c,donor=donor,replaced=both)


def preflight(out,setup,f257,f263,f266):
    ids = panel(f257,'report')
    val = torch.tensor(panel(f257,'validation')[:BATCH],device='cuda')
    baseline = {}
    for b in (1,2):
        model = fresh(f263/'Mean.pt',b)
        x,_ = encode(model,ids)
        wire = transmit(model,x)
        path = f266/f'Mean-root{b}.npz'
        assert digest(path)==load(f266/'verified.json')['raw'][path.name]
        old = np.load(path)
        np.testing.assert_array_equal(wire,old['wire'])
        x.zero_()
        pred = decode(model,wire,b,'root')[0]
        np.testing.assert_array_equal(pred,old['pred'])
        baseline[str(b)] = float((pred==ids).mean())
        np.testing.assert_array_equal(decode(model,wire[::-1].copy(),b,'root')[0],pred[::-1])
        for j in range(2):
            np.testing.assert_array_equal(swap(swap(wire,j),j),wire)
            assert not np.array_equal(wire,swap(wire,j))
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
            x = Tree.tree(model,val)
            for y in x:
                y.retain_grad()
            target = discrete(x[-1],b)
            for a in (0.,.5,1.):
                mixed = channel(x[-1],b,a)
                assert torch.allclose(mixed,(1-a)*x[-1]+a*target,atol=1e-7)
            assert torch.equal(mixed,target)
            logits = model.descend(mixed,3)[0]
            loss = F.cross_entropy(logits.flatten(0,1),val.flatten())
        loss.backward()
        assert all(y.grad.norm(dim=-1).min()>0 for y in x)
        assert model.queries.grad.norm()>0
        model.zero_grad(set_to_none=True)
    # Keep graph capture separate from the eager root-only gradient test.
    model = fresh(f263/"Mean.pt",2)
    start = vector(model)
    step = Step(model,val,objective)
    assert torch.equal(start,vector(model))
    assert step.opt.state and all(not v.any() for s in step.opt.state.values() for v in s.values())
    for rate in (0.,1e-5):
        stats = step(val,torch.tensor(rate,device='cuda'))
        assert torch.isfinite(stats).all() and stats[1]>0
        assert torch.equal(start,vector(model))==(rate==0.)
    n = dict(prior=1,frozen=2,swap=2,anneal=3,gradient=2,inverse=2,updates=2)
    setup.update(observations=observations(SPEC,{k:(0,v) for k,v in n.items()}),baseline=baseline)
    write(out/'setup.json',setup)
    print(baseline)


def train(out,name,model,rows,val):
    starts,lr,alpha = schedule(name,len(rows)+63)
    ix,rates,ramp = [torch.as_tensor(a,device='cuda') for a in (starts,lr,alpha)]
    step = Step(model,rows[ix[0]].long(),objective)
    history = {}
    log = torch.empty((40000,7),device='cuda')
    t0 = time.monotonic()
    for i in range(40001):
        if i:
            model.alpha.copy_(ramp[i-1])
            log[i-1].copy_(step(rows[ix[i-1]].long(),rates[i-1]))
        if i and i%100==0:
            assert torch.isfinite(log[i-100:i]).all()
            if i%1000==0:
                print(name,i,float(log[i-100:i,0].mean()),'elapsed',time.monotonic()-t0)
        if i in CHECKS:
            current = history[str(i)] = evaluate(model,val,quick=True)
            print(name,i,current)
            if i==20000 and metrics.stop(history):
                break
    path = out/(name+'.pt')
    torch.save(model.state_dict(),path)
    record = out/(name+'-updates.npz')
    np.savez(record,starts=starts[:i],rates=lr[:i],ramp=alpha[:i],log=log[:i].cpu().numpy())
    return dict(history=history,steps=i,seconds=time.monotonic()-t0,
                weights=digest(path),log=digest(record))


def main(mode,out,f257,f263,f266):
    setup = bind(f257,SPEC,['subword_codec','subword_tree','subword_recursion',
                      'subword_precision','audit266','subword_binary','test_subword_binary','audit270'])
    assert '4090' in setup['device']
    for src,key in [(f263,'f263'),(f266,'f266')]:
        meta = load(src/'setup.json')
        record = load(src/'verified.json')
        assert record==load(src/'scores.json') and record['setup']==digest(src/'setup.json')
        assert meta['f257']==setup['f257']
        for m,h in meta['code'].items():
            assert digest(HERE/(m+'.py'))==h
        setup[key] = digest(src/'verified.json')
    assert meta['f263']==setup['f263']
    tree = load(f263/'verified.json')
    assert digest(f263/'Mean.pt')==tree['updates']['Mean']['weights']
    reference = tree['arms']['Mean']['levels'][3]['clean']['acc']
    source = stream(f257,'train')
    setup['starts'] = fingerprint(schedule('Sign',len(source))[0])
    out.mkdir(parents=True,exist_ok=True)
    if mode=='preflight':
        return preflight(out,setup,f257,f263,f266)
    old = load(out/'setup.json')
    assert old.pop('observations') and old.pop('baseline') and old==setup
    ids = panel(f257,'report')
    if mode=='run':
        assert not list(out.glob('*.pt'))
        rows = torch.tensor(np.asarray(source),device='cuda',dtype=torch.int32).unfold(0,64,1)
        updates,arms,correct = {},{},{}
        for name,b in ARMS.items():
            model = fresh(f263/'Mean.pt',b)
            info = updates[name] = train(out,name,model,rows,panel(f257,'validation'))
            raw = evaluate(model,ids)
            path = out/(name+'.npz')
            np.savez(path,**raw)
            info['raw'] = digest(path)
            arms[name] = metrics.measure(ids,raw)
            correct[name] = (raw['pred']==ids).mean(1)
            print(name,'report',arms[name]['acc'],arms[name]['exact'])
            del raw,model
        result = dict(setup=digest(out/'setup.json'),updates=updates,arms=arms,
                      decision=metrics.decision(arms,reference),
                      paired=metrics.interval(correct['Ramp']-correct['Sign']))
        write(out/'scores.json',result)
    else:
        assert mode=='verify'
        result = load(out/'scores.json')
        errors = {}
        for name,b in ARMS.items():
            model = fresh(out/(name+'.pt'),b)
            prev = dict(np.load(out/(name+'.npz')))
            raw = evaluate(model,ids,prior=prev)
            for key,value in raw.items():
                if key!='cost':
                    np.testing.assert_array_equal(value,prev[key])
            worst = float(np.abs(raw['cost']-prev['cost']).max())
            assert worst<=1e-5
            errors[name] = worst
        write(out/'agreement.json',errors)
        write(out/'verified.json',result)
    print(result['decision'])


if __name__=='__main__':
    assert __debug__
    main(sys.argv[1],*map(Path,sys.argv[2:]))
