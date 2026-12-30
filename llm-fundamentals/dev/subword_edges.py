"""F298. Train a tree with discrete messages across every layer."""
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

import audit298 as audit
import edge_tree as tree
from subword_binary import schedule, CHECKS
from subword_common import Step, bind, digest, load, observations, stream, vector, write
from subword_recursion import panel
from subword_tree import BATCH, objective

MODULES = ['audit266','audit270','audit280','subword_codec','subword_tree','subword_recursion',
           'subword_precision','subword_binary','trit_wire','test_subword_trits',
           'edge_tree','subword_edges','test_subword_edges','audit298']


def preflight(out,setup,f263,f280,source,ids):
    from test_subword_trits import edge
    from test_subword_edges import path_test
    edge(tree.FORMAT,'cuda')
    ref = np.load(f280/'Hybrid.npz')
    model = tree.fresh(f280/'Hybrid.pt','Root')
    for start in range(0,len(ids),BATCH):
        with torch.no_grad(),sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
            sub = slice(start,start+BATCH)
            packets = tree.written(model,torch.tensor(ids[sub],device='cuda'),True)
            np.testing.assert_array_equal(packets[-1],ref['wire'][sub])
            for d,k in [(0,'leaf'),(3,'pred')]:
                y = tree.opened(model,packets[d],d,True)[0].argmax(-1)
                np.testing.assert_array_equal(y.cpu().numpy().reshape(BATCH,64),ref[k][sub])
    val = torch.tensor(source[:BATCH],device='cuda')
    for name in tree.ARMS[1:]:
        path_test(tree.fresh(f263/'Mean.pt',name),val)
        m = tree.fresh(f263/'Mean.pt',name)
        saved = vector(m)
        run = Step(m,val,objective)
        assert torch.equal(saved,vector(m))
        assert run.opt.state and all(not v.any() for s in run.opt.state.values() for v in s.values())
        for rate in (0.,.00001):
            log = run(val,torch.tensor(rate,device='cuda'))
            assert torch.isfinite(log).all() and log[1]>0
            assert torch.equal(saved,vector(m))==(rate==0.)
        del m,run
    counts = dict(archives=2,reference=len(ids),order=40000,bytes=7,erased=2,gradients=2,
                  equivalence=2,quantizer=2,updates=4)
    setup['observations'] = observations(audit.SPEC,{k:(0,v) for k,v in counts.items()})
    write(out/'setup.json',setup)


@torch.no_grad()
def validate(m,val):
    acc = []
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda',dtype=torch.bfloat16):
        for x in torch.tensor(val,device='cuda').split(BATCH):
            start = m.tree(x)
            pred = torch.stack([m.descend(r,d)[0].argmax(-1).reshape(BATCH,64)
                                for d,r in enumerate(start)])
            acc.append((pred==x).float().mean((1,2)))
    return torch.stack(acc).mean(0).tolist()


def fit(out,m,rows,val,starts,lr):
    name = m.policy
    ix,rates = (torch.tensor(a,device='cuda') for a in (starts,lr))
    step = Step(m,rows[ix[0]].long(),objective)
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
        if i in CHECKS:
            history[str(i)] = validate(m,val)
            print(name,i,history[str(i)])
    path = out/(name+'.pt')
    torch.save(m.state_dict(),path)
    record = out/(name+'-updates.npz')
    np.savez(record,starts=starts,rates=lr,log=log.cpu().numpy())
    return dict(history=history,steps=i,seconds=time.monotonic()-t0,
                weights=digest(path),log=digest(record))


def main(mode,out,f257,f263,f280):
    assert mode in ('preflight','run','verify')
    setup = bind(f257,audit.SPEC,MODULES)
    assert '4090' in setup['device']
    train = stream(f257,'train')
    starts,rates,_ = schedule('Sign',len(train))
    setup.update(f263=digest(f263/'verified.json'),f280=digest(f280/'verified.json'))
    audit.bound(f263,f280,setup,starts)
    prior = np.load(f280/'Hybrid-updates.npz')
    np.testing.assert_array_equal(prior['rates'],rates)
    val,ids = (panel(f257,k) for k in ('validation','report'))
    if mode=='preflight':
        out.mkdir(parents=True,exist_ok=True)
        return preflight(out,setup,f263,f280,val,ids)
    old = load(out/'setup.json')
    assert old.pop('observations') and old==setup
    check = mode=='verify'
    if check:
        known = load(out/'scores.json')
    else:
        assert not list(out.glob('*.pt')) and not list(out.glob('*.npz'))
        rows = torch.tensor(np.asarray(train),device='cuda',dtype=torch.int32).unfold(0,64,1)
    s = dict(setup=digest(out/'setup.json'),scores={},raw={},updates={},effects={})
    wins,errors = {},{}
    for label in audit.LABELS:
        name = label.removeprefix('Frozen')
        if label in ('Up','Both'):
            if check:
                info = s['updates'][label] = known['updates'][label]
                audit.check_steps(out,label,info,starts)
                m = tree.fresh(out/(label+'.pt'),name)
            else:
                m = tree.fresh(f263/'Mean.pt',name)
                s['updates'][label] = fit(out,m,rows,val,starts,rates)
        else:
            m = tree.fresh(f280/'Hybrid.pt',name)
        path = out/(label+'.npz')
        raw = tree.evaluate(m,ids,check)
        if check:
            assert known['raw'][label]==digest(path)
            saved = dict(np.load(path))
            assert raw.keys()==saved.keys()
            for k in raw:
                if k!='cost':
                    np.testing.assert_array_equal(raw[k],saved[k])
            errors[label] = float(np.abs(raw['cost']-saved['cost']).max())
            assert errors[label]<1e-5
            raw = saved
        else:
            np.savez(path,**raw)
        s['raw'][label] = digest(path)
        if label in s['updates']:
            s['updates'][label]['raw'] = s['raw'][label]
        report = s['scores'][label] = audit.statistics(raw,ids)
        wins[label] = (raw['choice3']==ids).mean(1)
        print(label,'token',report['acc'],'exact',report['exact'])
        del m,raw
    for a,b in [('Both','Root'),('Up','Root'),('Both','Up'),('Both','FrozenBoth'),('Up','FrozenUp')]:
        s['effects'][a+'-'+b] = audit.interval(wins[a]-wins[b])
    s['checks'],s['decision'] = audit.verdict(s['scores'],s['effects'])
    if check:
        assert s==known
        write(out/'agreement.json',errors)
    write(out/('verified.json' if check else 'scores.json'),s)
    print(s['checks'],s['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==6
    main(sys.argv[1],*map(Path,sys.argv[2:]))
