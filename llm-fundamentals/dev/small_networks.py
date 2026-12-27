"""F00042. One active, separately trainable character predictor."""
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import matched_text as text
import tiny_experts as te

SEED=2742
BATCH=128
WINDOW=8
NGRAM=27**4
ALPHABET=b' abcdefghijklmnopqrstuvwxyz'
SIZES=(1,200,20000)


def samples(raw):
    lookup=np.full(256,-1,dtype=np.int16)
    lookup[list(ALPHABET)]=np.arange(27)
    values=lookup[np.frombuffer(raw,dtype=np.uint8)]
    assert (values>=0).all()
    return np.lib.stride_tricks.sliding_window_view(values,WINDOW+1).astype(np.int64)


def dispatch():
    return np.random.default_rng(SEED).permutation(NGRAM) % 20000


def suffix(x):
    tail=x[:,-4:]
    return tail[:,0]*(27**3)+tail[:,1]*(27**2)+tail[:,2]*27+tail[:,3]


def assign(rows,table,n):
    assert n in SIZES
    return table[suffix(rows[:,:WINDOW])]//(20000//n)


def schedule(n):
    for i in range(8):
        yield np.random.default_rng(SEED+1+i).permutation(n)


def occupancy(ids,n):
    hist={k:np.bincount(x,minlength=n) for k,x in ids.items()}
    result={}
    for k,x in hist.items():
        other=hist['G' if k=='S' else 'S']
        result[k]=dict(used=int((x>0).sum()),unused=int((x==0).sum()),singleton=int((x==1).sum()),
                       median=float(np.median(x)),max=int(x.max()),top_one_percent=float(
                           np.sort(x)[-math.ceil(.01*n):].sum()/len(ids[k])),
                       events_also_seen=float(x[other>0].sum()/x.sum()))
    result['overlap']=int(((hist['S']>0)&(hist['G']>0)).sum())
    return result,hist


def decisions(arms):
    if not all(arms[str(n)]['complete'] for n in (200,20000)):
        return dict(passed=False,stopped=True)
    base,big=[arms[str(n)]['checks'] for n in (200,20000)]
    before=big['S4']['S']-base['S4']['S']
    current=big['G4']['G']-base['G4']['G']
    old=base['G4']['S']-big['G4']['S']
    return dict(passed=before<=.05 and current<=.05 and old>=.05,stopped=False,
                acquisition_cost=before,new_cost=current,retained_gain=old)


class Counts:
    """A smoothed order-four frequency table updated after the same 128 targets."""
    def __init__(self):
        self.counts=np.zeros((NGRAM,27),np.int32)
        self.totals=np.zeros(NGRAM,np.int32)

    def loss(self,ids,targets):
        return np.log2((self.totals[ids]+2.7)/(self.counts[ids,targets]+.1))

    def add(self,ids,targets):
        np.add.at(self.counts,(ids,targets),1)
        np.add.at(self.totals,ids,1)


def count_baseline(train,probe,orders):
    model=Counts()
    train_ids={k:suffix(v[:,:WINDOW]) for k,v in train.items()}
    test_ids={k:suffix(v[:,:WINDOW]) for k,v in probe.items()}
    def test():
        return {k:float(model.loss(test_ids[k],v[:,-1]).mean()) for k,v in probe.items()}
    result=dict(checks={'start':test()},passes={},novel={})
    for index,ids in enumerate(orders):
        k='S' if index<4 else 'G'
        epoch=index%4+1
        group=k+str(epoch)
        err=0.
        for j in range(0,len(ids),BATCH):
            take=ids[j:j+BATCH]
            loc,y=train_ids[k][take],train[k][take,-1]
            err+=model.loss(loc,y).sum()
            model.add(loc,y)
        result['passes'][group]=float(err/len(ids))
        if epoch in (1,4):
            result['checks'][group]=test()
            result['novel'][group]={label:float((model.totals[idx]==0).mean()) for label,idx in test_ids.items()}
        assert model.totals.sum()==(index+1)*len(ids)
    return result


def tensor(a):
    return torch.from_numpy(a).to('cuda')


def outputs(net,rows,routes):
    with torch.no_grad():
        scores=[]
        for i in range(0,len(rows),1024):
            sample=rows[i:i+1024]
            logits=net.logits(sample[:,:WINDOW],routes[i:i+1024])
            scores.append(F.cross_entropy(logits,sample[:,-1],reduction='none'))
        values=torch.cat(scores).double().cpu().numpy()/math.log(2)
        assert len(values)==len(rows) and np.isfinite(values).all()
        return values


def hash_tensor(t):
    return hashlib.sha256(t.detach().contiguous().cpu().numpy()).hexdigest()


def checkpoint(a,n,tag,net):
    # State hashes cover Adam moments even at intermediate probes. Final snapshots
    # include counters and private prediction weights, sufficient for inference.
    parts=dict(weights=net.weights,steps=net.steps,m=net.m,v=net.v)
    hashes={k:hash_tensor(v) for k,v in parts.items()}
    if tag in ('S4','G4'):
        fn=a.out/f'{n}-{tag}.pt'
        if a.action=='run':
            torch.save({k:parts[k] for k in ('weights','steps')},fn)
        else:
            state=torch.load(fn,map_location='cpu',weights_only=True)
            for k,v in state.items():
                assert hash_tensor(v)==hashes[k]
    return hashes


def fit(a,n,train,probe,table,orders,initial):
    from independent_mlp import Bank
    net=Bank(n,seed=SEED,device='cuda')
    assert net.weights.shape==(n,3931)
    assert torch.equal(net.weights[0].expand_as(net.weights),net.weights)
    allocated={k:assign(x,table,n) for k,x in train.items()}
    test={k:tensor(assign(x,table,n)) for k,x in probe.items()}
    usage,hist=occupancy(allocated,n)
    ids={k:tensor(x) for k,x in allocated.items()}
    data={k:tensor(x) for k,x in train.items()}
    held={k:tensor(x) for k,x in probe.items()}
    result=dict(complete=False,n=n,params=n*3931,usage=usage,passes={},checks={},state={},age={})
    evidence={'counts-'+k:v for k,v in hist.items()}

    def check(tag):
        if tag!='start':
            result['state'][tag]=checkpoint(a,n,tag,net)
        result['checks'][tag]={}
        for k in 'SG':
            bits=outputs(net,held[k],test[k])
            if tag=='start':
                if k not in initial:
                    initial[k]=bits
                np.testing.assert_array_equal(bits,initial[k])
            evidence[tag+'-'+k]=bits
            result['checks'][tag][k]=float(bits.mean())
        print(n,tag,result['checks'][tag],flush=True)

    check('start')
    expected=np.zeros(n,dtype=np.int64)
    for i,order in enumerate(orders):
        k='S' if i<4 else 'G'
        epoch=i%4+1
        tag=k+str(epoch)
        loc=allocated[k][order]
        # Independently count each distinct (batch,expert) update.
        places=np.unique(np.arange(len(order))//BATCH*n+loc)
        fresh=np.bincount(places%n,minlength=n)
        expected+=fresh
        errors=[]
        total=torch.zeros((),dtype=torch.float64,device='cuda')
        for b,take in enumerate(tensor(order).split(BATCH)):
            rows=data[k][take]
            losses=net.step(rows[:,:WINDOW],rows[:,-1],ids[k][take])
            assert losses.shape==(len(rows),) and not losses.requires_grad
            errors.append(losses.double().sum())
            if len(errors)==256:
                total+=torch.stack(errors).sum()
                assert bool(torch.isfinite(total))
                errors.clear()
        if errors:
            total+=torch.stack(errors).sum()
        assert bool(torch.isfinite(total))
        elapsed=net.steps.detach().cpu().numpy().reshape(-1)
        np.testing.assert_array_equal(elapsed,expected)
        evidence[tag+'-steps']=elapsed.copy()
        result['age'][tag]=dict(total=int(expected.sum()),one=int((expected==1).sum()),
                                first_pass_one=int((fresh==1).sum()),median=float(np.median(expected)))
        result['passes'][tag]=float(total)/len(order)/math.log(2)
        if epoch in (1,4):
            check(tag)
            if epoch==1 and result['checks'][tag][k]>=math.log2(27):
                result['stop']=tag
                break
    else:
        result['complete']=True
        result['damage']=result['checks']['G4']['S']-result['checks']['S4']['S']
    path=a.out/f'{n}.npz'
    if a.action=='run':
        np.savez(path,**evidence)
    else:
        with np.load(path) as recorded:
            assert set(evidence)==set(recorded.files)
            for name,v in evidence.items():
                np.testing.assert_array_equal(recorded[name],v)
    return result


def experiment(a):
    te.configure()
    if a.action=='run':
        if a.out.exists() and any(a.out.iterdir()):
            raise FileExistsError('Use an empty output path')
        a.out.mkdir(exist_ok=True,parents=True)
    train,probe,metadata=text.corpora()
    train={k:samples(train[k]) for k in 'SG'}
    probe={k:samples(probe[k]) for k in 'SG'}
    table=dispatch()
    orders=list(schedule(len(train['S'])))
    assert len(train['S'])==len(train['G'])
    report=dict(arms={},data=metadata,seed=SEED,table=te.digest(table.tobytes()),
                schedule=[te.digest(x.tobytes()) for x in orders],
                device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                code={f:te.digest(Path(__file__).with_name(f).read_bytes()) for f in
                      ('independent_mlp.py','small_networks.py')})
    report['counts']=count_baseline(train,probe,orders)
    initial={}
    for n in SIZES:
        report['arms'][str(n)]=fit(a,n,train,probe,table,orders,initial)
        gc.collect()
        torch.cuda.empty_cache()
    report['decision']=decisions(report['arms'])
    print(report['decision'])
    if a.action=='run':
        te.save_json(a.out,report)
    else:
        assert report==json.loads((a.out/'summary.json').read_text())


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['run','verify','page'])
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    if args.action=='page':
        from networks_page import render
        render(args.out)
    else:
        experiment(args)
