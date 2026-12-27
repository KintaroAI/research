"""F00081. A third Transformer only after consecutive evidence of high pair losses."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np
import torch

import branch_gate as bg
import swapped_vowels as swapped
from swapped_vowels import original as pair, te
from third_text import st, slow, cold, ROWS, POINTS

LOG2=math.log(2.)
HAZARD=1/256
NAMES=('live','saved','clone')


def three(cost,prior):
    """Losses in bits, with independent priors before each character."""
    assert cost.ndim==2 and cost.shape[1]==3
    x,y,z=prior
    assert min(prior)>=0 and abs(x+y+z-1)<1e-12
    recorded=np.empty(len(cost))
    weights=np.empty((len(cost),3))
    other=HAZARD/2
    for i,(a,b,c) in enumerate(np.exp2(-cost).tolist()):
        weights[i]=x,y,z
        u,v,w=a*x,b*y,c*z
        evidence=u+v+w
        recorded[i]=-math.log2(evidence)
        scale=(1.-3*other)/evidence
        x,y,z=u*scale+other,v*scale+other,w*scale+other
    np.testing.assert_allclose(weights.sum(1),1.,atol=1e-12,rtol=0)
    return recorded,weights


def split_prior(prior,parent):
    mass=[1.-prior,prior]
    mass[parent]*=.5
    return (*mass,mass[parent])


def logits_cost(raw):
    return raw.detach().cpu().numpy().astype(np.float64)/LOG2


def probes(nets,tests):
    if len(nets)==2:
        return st.readout(nets,tests)
    out={}
    for k,rows in tests.items():
        raw=torch.cat([torch.stack([st.sv.predict(m,batch) for m in nets],1)
                       for batch in rows.split(32)])
        cost=logits_cost(raw)
        routed,_=three(cost,[1/3]*3)
        out[k]=dict(routed=float(routed.mean()),**{name:float(cost[:,i].mean())
                                                 for i,name in enumerate(NAMES)})
    return out


def clone_from(nets,opts,steps,parent):
    new=deepcopy(nets[parent])
    opt=slow.slow_optimizer(new)
    opt.load_state_dict(deepcopy(opts[parent].state_dict()))
    assert te.model_hash(new)==te.model_hash(nets[parent])
    assert all(x.data_ptr()!=y.data_ptr() for x,y in zip(nets[parent].parameters(),new.parameters(),strict=True))
    slow.compare(opt.state_dict(),opts[parent].state_dict())
    nets.append(new)
    opts.append(opt)
    steps.append(steps[parent])
    pair.clocks(opts,steps)


def tick(nets,opts,steps,row):
    # A newly opened branch gets first priority for exact ties only.
    order=[2,0,1]
    count=[steps[i] for i in order]
    raw,idx=st.fit([nets[i] for i in order],[opts[i] for i in order],count,row)
    winner=order[idx]
    steps[winner]+=1
    assert count==[steps[i] for i in order]
    cold.rate(opts[winner],steps[winner])
    return raw[:,[1,2,0]],winner


def trace(old,extra,selected,parent):
    cut=len(old)
    first=logits_cost(torch.stack(old)).reshape(-1,2)
    later=logits_cost(torch.stack(extra)).reshape(-1,3)
    boundary=np.vstack((first,[0.,0.]))
    # The appended row exposes the probability before the next target.
    w=st.win.tp.filter_prior(boundary,switch=HAZARD)
    early=st.win.tp.mix_loss(first,w[:-1])
    begin=split_prior(w[-1],parent)
    new,prior=three(later,begin)
    best=later.reshape(-1,te.T,3).sum(1)[:,[2,0,1]].argmin(1)
    np.testing.assert_array_equal(np.asarray(selected[cut:]),np.array([2,0,1])[best])
    np.testing.assert_array_equal(later[:te.T,parent],later[:te.T,2])
    full=np.r_[early,new]
    means=np.column_stack([np.r_[first[:,j],later[:,j]].reshape(-1,te.T).mean(axis=1) for j in (0,1)])
    return dict(live=means[:,0],saved=means[:,1],clone=later[:,2].reshape(-1,te.T).mean(1),
                routed=full.reshape(-1,te.T).mean(1),choice=np.array(selected),
                clone_prior=prior[:,2].reshape(-1,te.T).mean(axis=1),initial_mass=np.array(begin))


def model_state(nets,opts,steps):
    return [dict(model=m.state_dict(),opt=o.state_dict(),step=n) for m,o,n in zip(nets,opts,steps,strict=True)]


def run(a,key,seed,ref,control,stream,tests,gate,parent_selector=None):
    nets,opts,steps=pair.restore(a.base/(key+'-winner.pt'),ref,seed)
    initial=probes(nets,tests)
    assert initial==control['initial']
    monitor=bg.Gate()
    for signal in bg.read(a.base,key):
        monitor.observe(signal)
    assert monitor.first is None
    start=monitor.step
    history,extra,selected,margins=[],[],[],[]
    measures={}
    split=None
    for i,row in enumerate(stream,1):
        if split is None:
            raw,who=st.fit(nets,opts,steps,row[None])
            cold.rate(opts[who],steps[who])
            history.append(raw)
            means=logits_cost(raw).mean(axis=0)
            margins.append(monitor.observe(min(means)))
            if monitor.first:
                assert i==gate['delay']==monitor.first-start
                parent=who if parent_selector is None else parent_selector(history)
                prior=probes(nets,tests)
                clone_from(nets,opts,steps,parent)
                split=dict(at=i,parent=parent,prior=prior,after=probes(nets,tests),margins=margins,
                           clocks=list(steps),hashes=[te.model_hash(n) for n in nets])
                print(key,'branched',i,parent,pair.costs(initial,prior),flush=True)
            else:
                assert i<gate['delay']
        else:
            raw,who=tick(nets,opts,steps,row[None])
            extra.append(raw)
        selected.append(who)
        if i in POINTS:
            pair.clocks(opts,steps)
            held=probes(nets,tests)
            result=pair.costs(initial,held)
            counts=np.bincount(selected,minlength=3)
            base_clocks=np.array(ref['steps'][str(cold.END)]+[split['clocks'][2]])
            np.testing.assert_array_equal(np.asarray(steps)-base_clocks,counts)
            measures[str(i)]=dict(probes=held,result=result,counts=counts.tolist(),
                                  clocks=list(steps),hashes=[te.model_hash(m) for m in nets])
            print(key,'at',i,counts,result,flush=True)
            if result['stop'] and i<ROWS:
                break
    log=trace(history,extra,selected,parent)
    assert all(np.isfinite(v).all() for v in log.values())
    cut=split['at']
    with np.load(a.altered/(key+'-winner.npz')) as z:
        for field in ('live','saved','choice','routed'):
            np.testing.assert_array_equal(log[field][:cut],z[field][:cut])
        common=float(z['routed'][:512].mean()-log['routed'][:512].mean())
    for t,v in measures.items():
        v['online']=float(log['routed'][:int(t)].mean())
    gap=measures['512']['probes']['H']['routed']-control['at']['512']['probes']['H']['routed']
    slow.write_check(a.out,key,model_state(nets,opts,steps),log,a.action=='verify')
    return dict(end=i,at=measures,split=split,initial=initial,online_gain512=common,new_cost512=gap,
                parameters=sum(p.numel() for m in nets for p in m.parameters()),
                passed=i==ROWS and result['pass_scores'] and gap<=.03)


def experiment(a,selector=None):
    te.configure()
    if a.action=='run':
        a.out.mkdir(parents=True,exist_ok=True)
        if any(a.out.iterdir()):
            raise FileExistsError('Choose an empty folder')
    gate=bg.screen(a)
    archives={k:(getattr(a,k)/'summary.json').read_bytes()
              for k in ('base','second','plain','ordered','altered')}
    source={k:te.digest(raw) for k,raw in archives.items()}
    original=json.loads(archives['base'])
    control=json.loads(archives['altered'])
    seed=original['seed']
    assert source['base']==control['source'] and source['plain']==control['plain']
    assert control['script']==te.digest(Path(swapped.__file__).read_bytes())
    report=dict(source=source,screen=gate,arms={},seed=seed,device=torch.cuda.get_device_name(),
                script=te.digest(Path(__file__).read_bytes()),gate=te.digest(Path(bg.__file__).read_bytes()),
                torch=str(torch.__version__))
    print('screen',gate['passed'],flush=True)
    if gate['passed']:
        raw,tests,_,data=pair.data(seed)
        stream=swapped.swap(raw)
        tests['H']=swapped.swap(tests['H'])
        assert data==control['data'] and swapped.check_split(stream,tests,seed)==control['changed']
        for key in ('SG','GS'):
            report['arms'][key]=run(a,key,seed,original['arms'][key]['winner'],
                    control['arms'][key]['winner'],stream,tests,gate['checks'][key]['altered'],parent_selector=selector)
    report['passed']=gate['passed'] and all(v['passed'] for v in report['arms'].values())
    if a.action=='run':
        te.save_json(a.out,report)
    else:
        assert report==json.loads((a.out/'summary.json').read_text())


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['run','verify','page'])
    for name in ('base','second','plain','ordered','altered','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    args=cli.parse_args()
    if args.action=='page':
        from third_branch_page import render
        render(args)
    else:
        experiment(args)
