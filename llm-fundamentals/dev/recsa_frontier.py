"""F505. Frozen chronological summary experiment on matched long histories."""
from pathlib import Path
import sys
import torch
import numpy as np

import recsa_clock as clock
import recsa_position as dense
import recsa_clockscores as scores
from recsa_prefix import inputs,ends,forecast,logits,prompt
from subword_common import HERE,load,digest,write,observations,vector

SPEC = HERE.parent/'tasks/00493-recsa-frontier.json'
MODULES = dense.MODULES+['recsa_clock','recsa_clockscores','recsa_frontier',
                         'test_recsa_frontier','audit505']
eq = np.testing.assert_array_equal
LENGTHS = {16384:ends(16384),65536:ends(65536)[3::4]}


def sources(args):
    f492,f503 = args[-2:]
    setup,seq,data,model,anchor,ref = dense.sources(args[:-1])
    prev = load(f503/'setup.json')
    assert all(prev[k]==v for k,v in setup.items())
    r = load(f503/'verified.json')
    assert r==load(f503/'scores.json') and r['setup']==digest(f503/'setup.json')
    assert r['raw']==digest(f503/'outputs.npz')
    setup['f503'] = digest(f503/'verified.json')
    setup['parent_spec'] = setup['spec_sha256']
    setup['spec_sha256'] = digest(SPEC)
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    setup['code'].update({key:digest(HERE/(key+'.py')) for key in MODULES})
    a = dict(reference=anchor['Lead4k'],tgt=data['tgt'])
    with np.load(f492/'outputs.npz') as old:
        for n,ix in LENGTHS.items():
            k = str(n)
            sl = slice(None) if n==16384 else slice(3,None,4)
            eq(ix,old[k+'ends'][sl])
            a[k+'reset'] = old['DenseLong4096'][sl]
            a[k+'base'] = old['DenseLong4096choice'][sl]
            a[k+'target'] = old[k+'targets'][sl]
            eq(a[k+'target'],old['4096targets'][sl])
            a[k+'layout'] = clock.layout(n)
    return setup,seq,data,model,a


def check(model,seq,a):
    from test_recsa_frontier import fixtures
    fixtures()
    rot = clock.rotations(4096,'cuda')
    for i,end in enumerate(ends(16384)):
        x,y = inputs(seq,int(end),4096)
        bits,choice = forecast(logits(model,None,x,rot),y)
        eq(bits.numpy(),a['16384reset'][i])
        eq(choice.cpu().numpy(),a['16384base'][i])
    x = seq[:16384].view(1,-1)
    y = x.clone()
    y[:,11998:] = (y[:,11998:]+317)%10000
    for arm in clock.ARMS:
        t = torch.tensor([11997],device='cuda')
        assert torch.equal(clock.forward(model,x,arm,t),clock.forward(model,y,arm,t))


def ordinary(model,seq,n,arm):
    rows = []
    for end in LENGTHS[n]:
        x,y = inputs(seq,int(end),n)
        rows.append(forecast(clock.forward(model,x,arm),y))
    b,c = [torch.stack(x).cpu().numpy() for x in zip(*rows)]
    return b,c.astype('i2')


def names(model,data,case,arm):
    x,q,cue = prompt.extend(data,16384,case=='Gap')
    ids = torch.as_tensor(x.reshape(256,-1),device='cuda')
    pos = torch.as_tensor(q.repeat(2),device='cuda')
    answers = torch.as_tensor(data['tgt'].repeat(2,axis=0),device='cuda')
    log,first = [],[]
    for i in range(0,256,4):
        sl = slice(i,i+4)
        z = clock.forward(model,ids[sl],arm,pos[sl])
        log.append(z.double().log_softmax(-1).gather(-1,answers[sl])/np.log(2))
        first.append(z.argmax(-1))
    return dict(scores=torch.cat(log).view(128,2,2).cpu().numpy(),cue=cue,q=q,
                first=torch.cat(first).view(128,2).cpu().numpy().astype('i2'))


@torch.no_grad()
def main(mode,out,*args):
    torch.set_float32_matmul_precision('highest')
    setup,seq,data,model,a = sources(args)
    out.mkdir(exist_ok=True,parents=True)
    path = out/'setup.json'
    if mode=='preflight':
        check(model,seq,a)
        setup['observations'] = observations(SPEC,dict(archives=(0,4),reset=(0,28),coverage=(0,2),
                                                       causal=(0,5),literal=(0,5),gates=(0,5)))
        write(path,setup)
        print('Dense resets, phases, direct averages, causality and accounting passed')
        return
    prev = load(path)
    assert all(prev[k]==v for k,v in setup.items()) and not any(o['value'] for o in prev['observations'])
    frozen = vector(model)
    for arm in clock.ARMS:
        for n in LENGTHS:
            k = arm+str(n)
            a[k+'bits'],a[k+'choice'] = ordinary(model,seq,n,arm)
            print(arm,n,a[k+'bits'].mean(),flush=True)
        for case in ('Lead','Gap'):
            x = names(model,data,case,arm)
            a.update({arm+case+key:v for key,v in x.items()})
            if arm=='Local' and case=='Gap':
                eq(x['scores'][:,0],x['scores'][:,1])
            wins = scores.strict(x['scores'])
            print(arm,case,wins.sum(),(wins*scores.strict(a['reference'])).sum(),flush=True)
        assert all(np.isfinite(v).all() for v in a.values())
        assert torch.equal(frozen,vector(model))
    file = out/'outputs.npz'
    if mode=='run':
        with file.open('xb') as f:
            np.savez(f,**a)
    else:
        with np.load(file) as saved:
            assert set(saved.files)==set(a)
            for k,v in a.items():
                eq(v,saved[k],strict=True)
    report = scores.summary(a)
    write(out/('scores.json' if mode=='run' else 'verified.json'),
          dict(**report,setup=digest(path),raw=digest(file)))
    print(report['decision'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
