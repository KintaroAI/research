"""F266. Measure precision robustness at the root and along every edge."""
from pathlib import Path
import math
import sys

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

from subword_codec import payload, restore, unit
from subword_tree import Tree, ARMS, BATCH
from subword_common import HERE, bind, digest, load, observations, write
from subword_recursion import panel

SPEC = HERE.parent/'tasks/00254-subword-precision.json'
CLIP = {8:4., 4:2.75, 2:1.5, 1:1.}
POLICIES = ('root','descent','tree')


def pack(x,bits):
    """Two unit vectors, low component first in every byte."""
    if not torch.isfinite(x).all():
        raise ValueError("nonfinite input to scalar encoder")
    if bits==16:
        return payload(x.float().cpu().numpy())
    m = 2**bits-1
    v = (x.double().reshape(len(x),512)*(16/CLIP[bits])).clamp(-1,1)
    codes = torch.floor((v+1)*(m/2)+.5).to(torch.int32)
    step = torch.arange(0,8,bits,dtype=torch.int32,device=x.device)
    raw = (codes.reshape(len(x),-1,8//bits) << step).sum(-1)
    return raw.to(torch.uint8).cpu().numpy()


def unpack(raw,bits,device):
    if bits==16:
        return restore(raw,device)
    assert raw.shape[1]==64*bits and raw.dtype==np.uint8
    v = torch.as_tensor(raw,device=device,dtype=torch.int32)
    step = torch.arange(0,8,bits,dtype=torch.int32,device=device)
    m = 2**bits-1
    codes = ((v[...,None]>>step)&m).view(len(v),2,256)
    x = (codes.float()*2-m)*(CLIP[bits]/(16*m))
    return unit(x).half().float()


def rounded(x,bits):
    return unpack(pack(x,bits),bits,x.device)


@torch.no_grad()
def encode(model,ids,bits):
    result = []
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        for xy in torch.as_tensor(ids,device='cuda').split(BATCH):
            child = model.encode(xy.reshape(-1,8))
            for d in range(1,4):
                child = model.merge(rounded(child,bits),d)
            result.append(pack(child,bits))
    return np.concatenate(result)


@torch.no_grad()
def decode(model,wire,bits,policy,targets=None,alternate=False):
    out,loss = [],[]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        for i,start in enumerate(range(0,len(wire),BATCH)):
            x = unpack(wire[start:start+BATCH],bits,'cuda')
            for d in (3,2,1):
                x = model.expand(x,d)
                if policy!='root':
                    x = rounded(x,bits)
            logits = model.read(x)
            out.append(logits.argmax(-1).reshape(-1,64))
            if targets is not None:
                y = torch.as_tensor(targets[start:start+BATCH],device='cuda').flatten()
                z = logits.flatten(0,1).double()
                if alternate:
                    cost = z.logsumexp(-1)-z.gather(-1,y[:,None]).squeeze(-1)
                else:
                    cost = F.cross_entropy(z,y,reduction='none')
                loss.append(cost.reshape(-1,64)/math.log(2))
    return (torch.cat(out).cpu().numpy().astype('<u2'),
            torch.cat(loss).cpu().numpy() if loss else None)


def frozen(f263,name):
    model = Tree(name)
    model.load_state_dict(torch.load(f263/(name+'.pt'),map_location='cpu',weights_only=True))
    return model.eval().cuda()


def source(f263,name):
    with np.load(f263/(name+'.npz')) as f:
        return f['ids'],f['wire3'],f['pred'][3,0],f['loss'][3,0]


def check_inverse(raw,bits,x):
    from audit266 import unpack_reference
    # Compare to unrounded float64 to avoid masking a shared FP16 tie choice.
    np.testing.assert_allclose(x.cpu().numpy(),unpack_reference(raw,bits),rtol=.00051,atol=1e-7)


def preflight(out,setup,f257,f263):
    from audit266 import pack_reference
    grid = torch.linspace(-.34,.34,512*16,device='cuda').reshape(-1,2,256).half().float()
    grid[0] = 0
    for bits in CLIP:
        raw = pack(grid,bits)
        assert raw.shape==(16,64*bits)
        np.testing.assert_array_equal(raw,pack_reference(grid.cpu().numpy(),bits))
        x = unpack(raw,bits,'cuda')
        check_inverse(raw,bits,x)
        assert torch.isfinite(x).all()
        assert torch.allclose(x.norm(dim=-1),torch.ones(16,2,device='cuda'),atol=1e-3)
    ids = panel(f257,'report')
    baseline = {}
    for name in ARMS:
        model = frozen(f263,name)
        truth,wire,prior,loss = source(f263,name)
        np.testing.assert_array_equal(ids,truth)
        np.testing.assert_array_equal(encode(model,ids,16),wire)
        y,z = decode(model,wire,16,'root',ids)
        np.testing.assert_array_equal(y,prior)
        assert abs(z-loss).max()<=1e-5
        truth.fill(0)
        donor = decode(model,np.roll(wire,len(ids)//2,axis=0),16,'tree')[0]
        np.testing.assert_array_equal(donor,np.roll(prior,len(ids)//2,axis=0))
        acc = float((y==ids).mean())
        assert acc-(donor==ids).mean()>.3
        baseline[name] = acc
    n = dict(reference=4096,inputs=2,damage=2,pack=4,source=2,count=4,finite=4)
    setup.update(baseline=baseline,observations=observations(SPEC,{k:(0,v) for k,v in n.items()}))
    print(baseline)
    write(out/'setup.json',setup)


def run(out,f263,prior=None):
    from audit266 import measure, decision
    data,delta,raw_hash = {},{},{}
    for name in ARMS:
        model = frozen(f263,name)
        ids,wire,_,_ = source(f263,name)
        root = restore(wire,'cuda')
        rows = data[name] = {}
        for bits in (16,*CLIP):
            original = pack(root,bits)
            for policy in (('root',) if bits==16 else POLICIES):
                label = f'{policy}{bits}'
                path = out/f'{name}-{label}.npz'
                packet = encode(model,ids,bits) if policy=='tree' else original
                old = None
                if prior:
                    assert digest(path)==prior['raw'][path.name]
                    old = dict(np.load(path))
                    np.testing.assert_array_equal(old['wire'],packet)
                    packet = old['wire']
                if bits!=16:
                    check_inverse(packet,bits,unpack(packet,bits,'cuda'))
                pred,cost = decode(model,packet,bits,policy,ids,alternate=bool(prior))
                donor = decode(model,np.roll(packet,len(ids)//2,axis=0),bits,policy)[0]
                np.testing.assert_array_equal(donor,np.roll(pred,len(ids)//2,axis=0))
                if prior:
                    np.testing.assert_array_equal(old['pred'],pred)
                    np.testing.assert_array_equal(old['donor'],donor)
                    delta[path.name] = float(np.max(abs(cost-old['cost'])))
                    assert delta[path.name]<=1e-5
                    cost = old['cost']
                else:
                    assert not path.exists()
                    np.savez(path,wire=packet,pred=pred,donor=donor,cost=cost)
                raw_hash[path.name] = digest(path)
                rows[label] = measure(ids,pred,cost,donor,packet)
                r = rows[label]
                print(name,label,r['acc'],r['exact'],r['leaves'])
    record = dict(arms=data,raw=raw_hash,setup=digest(out/'setup.json'),decision=decision(data))
    if prior:
        assert record==prior
        write(out/'agreement.json',delta)
        write(out/'verified.json',record)
    else:
        write(out/'scores.json',record)
    print(record['decision'])


def main(mode,out,f257,f263):
    setup = bind(f257,SPEC,['subword_precision','subword_codec','subword_tree',
                            'subword_recursion','audit266','test_subword_precision'])
    assert '4090' in setup['device']
    record = load(f263/'verified.json')
    assert record==load(f263/'scores.json') and record['setup']==digest(f263/'setup.json')
    old = load(f263/'setup.json')
    assert old['f257']==setup['f257']
    for k,v in old['code'].items():
        assert v==digest(HERE/(k+'.py'))
    for name,u in record['updates'].items():
        assert digest(f263/(name+'.pt'))==u['weights']
        assert digest(f263/(name+'.npz'))==u['raw']
    setup['f263'] = digest(f263/'verified.json')
    out.mkdir(exist_ok=True,parents=True)
    if mode=='preflight':
        return preflight(out,setup,f257,f263)
    known = load(out/'setup.json')
    assert known.pop('baseline') and known.pop('observations') and known==setup
    assert mode in ('run','verify')
    run(out,f263,load(out/'scores.json') if mode=='verify' else None)


if __name__=='__main__':
    assert __debug__
    main(sys.argv[1],*map(Path,sys.argv[2:]))
