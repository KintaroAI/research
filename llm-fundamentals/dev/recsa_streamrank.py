"""F553. Confirm Found address choices and their effects on two frozen readers."""
from pathlib import Path
import sys

import numpy as np
import torch

import recsa_streamrank_data as data
import recsa_streamrank_stats as stats
import recsa_sharedprice_read as readers
from recsa_sharedprice import causal
from recsa_stream_read import future
from recsa_utility_data import archive
from subword_common import digest,load,write,observations

eq = np.testing.assert_array_equal


def run(models,k,row,i=slice(None)):
    args = tuple(row[name][i] for name in ('query','target','records','cosine'))
    return readers.run(models,k,*args,count=True)


def qualify(root,cfg,paths,models,panels,pilot,packet,order,ranker,raw):
    from test_recsa_streamrank import tests
    tests()
    data.exclusion(root,paths,packet)
    data.replay(paths,ranker)
    q,y,x = pilot[:,224:320],pilot[:,320:],pilot[:,:128]
    base = future(models[0],q,y)
    good = float((base-future(models[0],q,y,x)).mean())
    damaged = float((base-future(models[0],q,y,np.roll(x,1,axis=0))).mean())
    assert len(q)==256 and good>=.02 and good>damaged
    cfg['control'] = [good,damaged]
    summary = load(paths[549]/'verified.json')['results']
    check = np.r_[0:32,3072:3104]
    cfg['original'] = {}
    for name in data.SELECT:
        row = data.select(paths,raw,name,'Original',packet,order,panels[name])
        count = int(row['hit'].sum())
        assert count==summary[name]['hits']==(890 if name=='Even' else 1052)
        cfg['original'][name] = [int(row['hit'][:,0].sum()),count]
        for k in data.READ:
            trace = run(models,k,row,check)
            prior = archive(paths[549],name+'-'+k)
            for field,z in trace.items():
                eq(prior[field][check],z)
            inputs = tuple(row[key][check] for key in ('query','target','records','cosine'))
            causal(models,k,trace,*inputs)
            q,y,bank,cos = inputs
            reverse = readers.run(models,k,q,y,bank[:,::-1].copy(),cos[:,::-1].copy())
            np.testing.assert_allclose(trace['cost'],reverse['cost'],rtol=0,atol=2.e-5)
        print('Both banks recovered',name,cfg['original'][name],flush=True)
    cfg['observations'] = observations(data.SPEC,dict(archives=(0,len(paths)),separate=(0,3072),
        addresses=(0,12288),comparator=(0,12288),reader=(0,128),causal=(0,2),
        positive=(0,len(pilot)),verdict=(0,9)))


def protected(path,values,verify):
    assert all(np.isfinite(x).all() for x in values.values())
    if verify:
        with np.load(path) as record:
            assert set(record.files)==set(values)
            for k,v in values.items():
                eq(v,record[k],strict=True)
    else:
        with path.open('xb') as f:
            np.savez_compressed(f,**values)
    return digest(path)


def measure(out,verify,paths,models,panels,packet,order,raw):
    hashes = dict(selection=protected(out/'selection.npz',raw,verify))
    summary = {}
    for name in data.SELECT:
        views = {m:data.select(paths,raw,name,m,packet,order,panels[name]) for m in data.MODES}
        costs,compact = {},{}
        for k in data.READ:
            base = archive(paths[549],name+'-'+k)
            costs[k,'Original'] = base['cost']
            for m in ('Exact','Found'):
                z = run(models,k,views[m])
                costs[k,m] = z['cost']
                if k=='Shared':
                    eq(z.pop('reference'),base['reference'])
                    eq(z['read'][:,0],base['read'][:,0])
                    z['read'] = z['read'][:,1:]
                for field,x in z.items():
                    compact[m+'_'+k+'_'+field] = x
                print(name,m,k,'replayed',flush=True)
        hashes[name] = protected(out/(name+'.npz'),compact,verify)
        summary[name] = stats.evaluate(name,panels[name],views,costs)
        print(name,'decisions',{k:v['decision'] for k,v in summary[name].items()},flush=True)
    return dict(raw=hashes,metrics=summary,costs=stats.accounting(),decision=summary['Even']['Shared']['decision'])


@torch.no_grad()
def main(mode,out,root):
    assert mode in ('preflight','run','verify')
    cfg,paths,models,count,panels,pilot,packet,order,ranker = data.bind(root)
    out.mkdir(parents=True,exist_ok=True)
    path = out/'setup.json'
    if mode!='preflight':
        approved = load(path)
        assert all(approved[k]==v for k,v in cfg.items())
        assert all(o['value']==0 for o in approved['observations'])
    raw = data.proposals(paths,models[1],ranker,packet,order)
    if mode=='preflight':
        qualify(root,cfg,paths,models,panels,pilot,packet,order,ranker,raw)
        assert cfg['frozen']==data.frozen(models,count,ranker[0])
        write(path,cfg)
        print('F548 and F549 anchor, chronology, positive and damaged controls passed',flush=True)
        return
    verify = mode=='verify'
    result = measure(out,verify,paths,models,panels,packet,order,raw)
    assert cfg['frozen']==data.frozen(models,count,ranker[0])
    result['setup'] = digest(path)
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)


if __name__=='__main__':
    assert __debug__
    main(sys.argv[1],*map(Path,sys.argv[2:]))
