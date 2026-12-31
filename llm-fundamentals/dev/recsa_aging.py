"""F506. Measure one prior mass per visible scale with two local-band widths."""
from pathlib import Path
import sys
import numpy as np
import torch

import recsa_bands as clock
import recsa_frontier as old
from recsa_clockscores import strict,ci,verdict
from recsa_prefix import inputs,forecast,prompt
from subword_common import HERE,load,digest,write,observations,vector

SPEC = HERE.parent/'tasks/00494-recsa-aging.json'
MODULES = old.MODULES+['recsa_bands','recsa_aging','test_recsa_aging','audit506']
eq = np.testing.assert_array_equal
LENGTHS = old.LENGTHS


def decision(gain,price,same,total):
    if gain[0]<.03 or price[0]>=.03 or 10*same<9*total:
        return 'negative'
    return 'success' if gain[1]>0 and price[2]<.03 else 'inconclusive'


def metrics(a):
    rows,decisions,tests = {},{},{}
    dense = strict(a['reference'])
    for arm in clock.ARMS:
        local = 'Local'+arm[-1]
        row = {}
        for n in ('16384','65536'):
            b = a[arm+n+'bits']
            ok = a[arm+n+'choice']==a[n+'target']
            error = (a[n+'base']==a[n+'target'])*1.-ok
            row[n] = dict(bits=float(b.mean()),correct=int(ok.sum()),
                          extra=ci((b-a[n+'reset']).mean(1)),error=ci(error.mean(1)),
                          local=ci((b-a[local+n+'bits']).mean(1)),
                          changed=int((a[arm+n+'choice']!=a[local+n+'choice']).sum()))
        for k in ('Lead','Gap'):
            win = strict(a[arm+k+'scores'])
            ref = strict(a[local+k+'scores'])
            row[k] = dict(pairs=int(win.sum()),first=int((a[arm+k+'first']==a['tgt']).sum()),
                          changed=int((a[arm+k+'first']!=a[local+k+'first']).sum()),
                          gain=ci((win-ref)*128))
            if k=='Lead':
                row[k]['same'] = int((win*dense).sum())
        rows[arm] = row
        decisions[arm] = verdict(row,int(dense.sum()))
        if arm.startswith('Age'):
            both = 'Both'+arm[-1]
            other = strict(a[both+'Lead'+'scores'])
            same = int((other*strict(a[arm+'Leadscores'])).sum())
            gain = ci((a[both+'16384bits']-a[arm+'16384bits']).mean(1))
            tests[arm] = dict(saved=gain,same=same,total=int(other.sum()),
                              decision=decision(gain,row['16384']['extra'],same,int(other.sum())))
    return dict(results=rows,decision=decisions,mechanism=tests)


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



def sources(args):
    path = args[-1]
    setup,seq,data,model,a = old.sources(args[:-1])
    prev = load(path/'setup.json')
    assert all(prev[k]==v for k,v in setup.items())
    r = load(path/'verified.json')
    assert r==load(path/'scores.json') and r['setup']==digest(path/'setup.json')
    assert r['raw']==digest(path/'outputs.npz')
    setup['f505'] = digest(path/'verified.json')
    setup['previous_spec'] = setup['spec_sha256']
    setup['spec_sha256'] = digest(SPEC)
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    setup['code'].update({key:digest(HERE/(key+'.py')) for key in MODULES})
    with np.load(path/'outputs.npz') as prior:
        for k,val in a.items():
            eq(val,prior[k])
        for arm in ('Local','Both'):
            for key in prior.files:
                if key.startswith(arm):
                    a[arm+'1'+key[len(arm):]] = prior[key]
    for n in LENGTHS:
        a[str(n)+'wide'] = clock.layout(n,4)
    return setup,seq,data,model,a


@torch.no_grad()
def main(mode,out,*args):
    torch.set_float32_matmul_precision('highest')
    setup,seq,data,model,a = sources(args)
    out.mkdir(exist_ok=True,parents=True)
    path = out/'setup.json'
    if mode=='preflight':
        from test_recsa_aging import fixtures
        fixtures()
        x = seq[:16384].view(1,-1)
        y = x.clone()
        y[:,11998:] = (y[:,11998:]+317)%10000
        for arm in clock.ARMS:
            t = torch.tensor([11997],device='cuda')
            assert torch.equal(clock.forward(model,x,arm,t),clock.forward(model,y,arm,t))
        for key in ('Local1','Both1'):
            for field,arr in zip(('bits','choice'),ordinary(model,seq,16384,key),strict=True):
                eq(arr,a[key+'16384'+field])
        setup['observations'] = observations(SPEC,dict(archives=(0,5),baseline=(0,28),
                                                       coverage=(0,4),future=(0,6),decisions=(0,5)))
        write(path,setup)
        print('Original 28 forecasts for two methods, direct sums and causal partitions passed')
        return
    prev = load(path)
    assert all(prev[k]==v for k,v in setup.items()) and not any(o['value'] for o in prev['observations'])
    frozen = vector(model)
    for arm in clock.NEW:
        for n in LENGTHS:
            k = arm+str(n)
            a[k+'bits'],a[k+'choice'] = ordinary(model,seq,n,arm)
            print(arm,n,a[k+'bits'].mean(),flush=True)
        for case in ('Lead','Gap'):
            x = names(model,data,case,arm)
            a.update({arm+case+key:v for key,v in x.items()})
            if arm=='Local4' and case=='Gap':
                eq(x['scores'][:,0],x['scores'][:,1])
            wins = strict(x['scores'])
            print(arm,case,wins.sum(),(wins*strict(a['reference'])).sum(),flush=True)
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
    report = metrics(a)
    write(out/('scores.json' if mode=='run' else 'verified.json'),
          dict(**report,setup=digest(path),raw=digest(file)))
    print(report['decision'],report['mechanism'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
