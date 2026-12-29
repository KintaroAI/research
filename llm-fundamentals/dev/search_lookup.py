"""F186. End-to-end sparse lookup on the same counterfactual records as F185."""
from pathlib import Path
import time
import sys
import numpy as np
import torch

import attention_replay as replay
import search_bind as base
import search_last as last
import search_records as records
import search_routes as audit
import search_shift as shift
from crossed_graph import digest, write

SPEC=audit.HERE.parent/'tasks/00174-search-lookup.json'
ARMS=('Full',*last.ARMS)
PROBES={'report':184003,'extra':185004}


def bind(archive,prior):
    assert audit.load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    assert torch.cuda.device_count()==1 and '4090' in torch.cuda.get_device_name()
    assert torch.get_float32_matmul_precision()=='highest'
    results=audit.load(prior/'verified.json')
    assert results['setup']==digest(prior/'setup.json')
    info=audit.load(prior/'setup.json')
    assert info['code']==digest(audit.HERE/'search_shift.py')
    assert info['base']['code']==audit.sources(*info['base']['code'])
    assert info['spec_sha256']==digest(shift.SPEC)
    data={name:records.probe(seed) for name,seed in PROBES.items()}
    for key in data:
        records.check_groups(data[key])
    assert records.digest(data['report'])==info['base']['inputs'][2]
    assert records.digest(data['extra'])==info['extra']
    for seed in base.SEEDS:
        r=results['results']['1'][str(seed)]
        assert r['qualified'] and r['sha']==digest(prior/'1'/f'bind-{seed}.pt')
        assert digest(archive/f'Dense-{seed}-final.pt')==audit.WEIGHTS[seed]
    return data,dict(spec_sha256=digest(SPEC),prior=digest(prior/'verified.json'),
      code=audit.sources('search_lookup','search_last','search_tree','attention_tiles','attention_replay'),
      device=torch.cuda.get_device_name(),torch=str(torch.__version__))


def native(model,seed,prior,x,name):
    ref=audit.load(prior/'verified.json')['results']['1'][str(seed)][name]['Full']
    z=base.scores(model,x)
    assert base.readout(z,records.parse(x))==ref and ref['correct']==384
    return z


def check_numpy(z):
    err=0.
    for mode in ('Fresh','Recent'):
        y,ids=last.read(z,z[-1],mode,check=True)
        for j in range(4):
            raw=z[:,j].cpu().numpy()
            pre=replay.Prefix(len(raw),64)
            pre.extend(raw[:,1:])
            mem=replay.Memory(pre)
            q=raw[-1,0].astype(float)
            cells=replay.descent(q,mem,4,recent=mode=='Recent',parts=8)
            assert set(ids[j].tolist())=={x//32 for x,w in cells if w==1}
            ans=replay.attend(q,mem,cells,4)[0]
            err=max(err,float(abs(ans-y[j].cpu().numpy()).max()))
    return err


def checks(model,raw):
    x=base.array(raw[:4,:-1])
    cache,initial,state=last.prefix(model,x)
    logits=last.logits(model,state)
    edit=x.clone()
    edit[:,-11:]=255-edit[:,-11:]
    alt=last.logits(model,last.prefix(model,edit)[2])
    delta=abs(logits-alt)
    prefix,move=float(delta[:,:-11].max()),float(delta[:,-11:].max())
    err=max(check_numpy(z) for z,_ in cache)
    tile=0.
    loc=records.parse(raw[:4])
    for name in last.ARMS:
        y,ids,e=last.last(model,x,cache,initial,name,check=True)
        if name=='Shared':
            tile=max(max(e),float(abs(y-logits[:,-1]).max()))
        if name=='Recent':
            assert torch.all(ids.sort(-1).values==torch.arange(52,56,device=x.device))
        if name=='Marked':
            assert torch.all(ids.sort(-1).values[:,:,:,2:]==torch.arange(54,56,device=x.device))
            np.testing.assert_array_equal(ids.sort(-1).values[:,:,:,:2].cpu().numpy(),
                   np.broadcast_to(np.sort(loc[:,:2],axis=1)[:,None,None,:2],(4,4,4,2)))
    return tile,err,prefix,move


def preflight(archive,prior,data):
    check=[]
    for seed in base.SEEDS:
        m=shift.restore(prior,archive,seed)
        for name,x in data.items():
            native(m,seed,prior,x,name)
        vals=checks(m,records.probe(184002))
        print(seed,'tile, numpy, prefix, edit',vals,flush=True)
        check.append(vals)
    tile,err,prefix,move=np.array(check).T
    assert max(tile.max(),err.max(),prefix.max())<=1e-4 and min(move)>.0001
    vals=[(0,2),(0,1536),(1,4),(0,256),(min(move),2),(max(tile),8),
          (max(err),64),(max(prefix),2),(0,512)]
    spec=audit.load(SPEC)
    return [dict(metric=g['metric'],group=g['group'],value=float(v),count=n)
          for g,(v,n) in zip(spec['input']+spec['control']+spec['measurement'],vals,strict=True)]


def summarize(z,loc,routes=None):
    r=base.readout(z,loc)
    p=z.argmax(-1).reshape(-1,4)
    r['question_changes']=int((p[:,::2]!=p[:,1::2]).sum())
    r['swap_changes']=int((p[:,:2]!=p[:,2:]).sum())
    if routes is not None:
        ids=np.sort(routes,axis=-1)
        assert ids.min()>=0 and ids.max()<56 and (np.diff(ids,axis=-1)>0).all()
        ask=(ids==loc[:,None,None,0:1]).any(-1)
        decoy=(ids==loc[:,None,None,1:2]).any(-1)
        changed=(ids[::2]!=ids[1::2]).any(-1)
        r['access']=dict(asked=ask.mean((1,2)).mean().item(),decoy=decoy.mean().item(),
             changed=changed.mean().item(),head_asked=ask.mean(0).tolist(),
             head_decoy=decoy.mean(0).tolist(),head_changes=changed.mean(0).tolist(),
             any_requested=int(ask.any((1,2)).sum()))
    return r


def trial(out,model,seed,prior,name,raw,verify):
    full=native(model,seed,prior,raw,name)
    loc=records.parse(raw)
    z={a:[] for a in last.ARMS}
    ids={a:[] for a in last.ARMS if a!='AllFinal'}
    for x in base.array(raw[:,:-1]).split(8):
        cache,initial,state=last.prefix(model,x)
        for arm in last.ARMS:
            y,r,_=last.last(model,x,cache,initial,arm)
            z[arm].append(y)
            if arm in ids:
                ids[arm].append(r)
    outputs={'Full':full,**{k:torch.cat(v).cpu().numpy() for k,v in z.items()}}
    routes={k:torch.cat(v).cpu().numpy() for k,v in ids.items()}
    summary={}
    for arm,y in outputs.items():
        assert np.isfinite(y).all()
        r=summarize(y,loc,routes.get(arm))
        if arm in ('Shared','Marked','Recent'):
            assert r['access']['changed']==0
        if arm=='Marked':
            assert r['access']['asked']==r['access']['decoy']==1
        if arm=='Recent':
            assert r['access']['asked']==r['access']['decoy']==0
        summary[arm]=r
        print(seed,name,arm,r['correct'],r['whole'],r['bands'],r['decoy'],
              'asked, decoy, changed',*[round(r['access'][k],4) for k in ('asked','decoy','changed')]
                 if arm in routes else [],flush=True)
    path=out/f'{seed}-{name}.npz'
    arrays=dict(**outputs,**{k+'_ids':v for k,v in routes.items()})
    if verify:
        with np.load(path,allow_pickle=False) as d:
            for k,v in arrays.items():
                np.testing.assert_array_equal(v,d[k])
    else:
        np.savez(path,**arrays)
    groups=summary['Fresh']['whole']
    ok=summary['Fresh']['passed'] and groups>=max(summary['Recent']['whole']+10,summary['Shared']['whole'])
    return dict(arms=summary,sha=digest(path),passed=ok)


@torch.inference_mode()
def main(mode,out,archive,prior):
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    start=time.monotonic()
    torch.use_deterministic_algorithms(True)
    data,meta=bind(archive,prior)
    out.mkdir(exist_ok=True,parents=True)
    f=out/'setup.json'
    if mode=='preflight':
        write(f,dict(meta,observations=preflight(archive,prior,data)))
        return
    verify=mode=='verify'
    assert mode in ('run','verify') and all(audit.load(f)[k]==v for k,v in meta.items())
    results={}
    for seed in base.SEEDS:
        model=shift.restore(prior,archive,seed)
        results[str(seed)]={key:trial(out,model,seed,prior,key,x,verify) for key,x in data.items()}
    passes=sum(all(r['passed'] for r in runs.values()) for runs in results.values())
    obj=dict(setup=digest(f),results=results,decision=('negative','inconclusive','success')[passes])
    if verify:
        assert obj==audit.load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),obj)
    print(mode,obj['decision'],round(time.monotonic()-start,2),'seconds')


if __name__=='__main__':
    main(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[4]),Path(sys.argv[5]))
