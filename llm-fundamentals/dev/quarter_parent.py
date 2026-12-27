"""F00091. Continue a returned parent on one out of every four of its wins."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import parent_returns as p
from parent_returns import fork, te, pair, slow, WARM, VISIT, LABELS

PERIOD=4


def policy(parent_wins):
    if parent_wins<0:
        raise ValueError('Count cannot be negative')
    # The counter advances on parent wins only. Other learners always get their own wins.
    return 'live' if (parent_wins+1)%PERIOD==0 else 'skip'


def decisions(live,skip,point):
    scores=point['scores']
    costs={k:scores[k]-live[k] for k in ('overall','G','X')}
    gains={k:skip[k]-scores[k] for k in ('overall','G','X')}
    saved=live['updates']-scores['updates']
    gates=dict(budget=3*saved>=live['updates'],cost=costs['overall']<=.01,
               benefit=gains['overall']>=.003,stability=point['worst']<=.03)
    return dict(extra=costs,gain=gains,saved=saved,gates=gates,
                passed=live['updates']==len(LABELS) and all(gates.values()))


def check(trace,parent,baseline):
    leads=trace['leader']
    active=leads==parent
    wins=np.cumsum(active)
    expected=np.where(active & (wins%PERIOD!=0),-1,leads)
    np.testing.assert_array_equal(trace['choice'],expected)
    which=np.flatnonzero(active)
    shared=int(which[PERIOD-1])+1 if len(which)>=PERIOD else len(leads)
    for k in ('losses','leader','priors','routed'):
        np.testing.assert_array_equal(trace[k][:shared],baseline[k][:shared])
    stop=shared-1 if len(which)>=PERIOD else shared
    np.testing.assert_array_equal(trace['choice'][:stop],baseline['choice'][:stop])
    if shared>stop:
        assert trace['choice'][stop]==parent and baseline['choice'][stop]==-1
    return shared


def quarter(a,label,seed,control,state,prior,seq,tests):
    nets,opts,steps=p.restore(state,seed)
    losses,leads,chosen,at=[],[],[],{}
    parent=control['parent']
    initial=control['initial']
    np.testing.assert_array_equal(prior,control['prior'])
    assert fork.probes(nets,tests)==initial
    count=0
    for i,row in enumerate(seq,1):
        loss,best,recipient=p.update(nets,opts,steps,row[None],parent,policy(count))
        count+=int(best==parent)
        losses.append(loss)
        leads.append(best)
        chosen.append(recipient)
        if i in (128,len(seq)):
            pair.clocks(opts,steps)
            at[str(i)]=p.assess(fork.probes(nets,tests),initial)
            if at[str(i)]['worst']>.15:
                break
    assert chosen.count(parent)==count//PERIOD
    assert steps==[entry['step']+chosen.count(j) for j,entry in enumerate(state)]
    raw=fork.logits_cost(torch.stack(losses))
    means=raw.mean(1)
    np.testing.assert_array_equal(leads,np.asarray(p.ORDER)[means[:,p.ORDER].argmin(1)])
    routed,weights=fork.three(raw.reshape(-1,3),prior)
    trace=dict(routed=routed.reshape(i,te.T).mean(1),losses=means,choice=np.array(chosen),
               leader=np.array(leads),priors=weights.reshape(i,te.T,3)[:,0,:])
    assert all(np.isfinite(z).all() for z in trace.values())
    with np.load(a.control/(label+'-skip.npz')) as baseline:
        shared=check(trace,parent,baseline)
    slow.write_check(a.out,label,fork.model_state(nets,opts,steps),trace,a.action=='verify')
    for tick,point in at.items():
        point['scores']=p.scores(trace,int(tick))
    visits=[]
    for j in range(0,i,VISIT):
        sl=slice(j,j+VISIT)
        visits.append(dict(source=LABELS[j],updates=[chosen[sl].count(k) for k in range(3)],
                           skipped=chosen[sl].count(-1),leads=leads[sl].count(parent),
                           loss=float(trace['routed'][sl].mean())))
    ref=control['arms']
    decision=decisions(ref['live']['at'][str(i)]['scores'],ref['skip']['at'][str(i)]['scores'],at[str(i)])
    print(label,i,count,at[str(i)]['scores'],decision,flush=True)
    return dict(end=i,at=at,visits=visits,steps=steps,hashes=[te.model_hash(net) for net in nets],
                parent=parent,wins=count,trained=chosen.count(parent),role=control['role'],
                matched=shared,decision=decision)


def experiment(a):
    te.configure()
    path=a.control/'summary.json'
    previous=json.loads(path.read_text())
    assert previous['script']==te.digest(Path(p.__file__).read_bytes())
    inputs={k:(getattr(a,k)/'summary.json').read_bytes() for k in ('base','second','pilot','repeat')}
    assert previous['source']=={k:te.digest(v) for k,v in inputs.items()}
    if a.action=='run':
        a.out.mkdir(exist_ok=True,parents=True)
        if any(a.out.iterdir()):
            raise FileExistsError('Choose an empty folder')
    g,meta=p.stories()
    for k,v in meta.items():
        assert previous['data'][k]==v
    report=dict(source=te.digest(path.read_bytes()),script=te.digest(Path(__file__).read_bytes()),
                period=PERIOD,cases={},device=torch.cuda.get_device_name(),torch=str(torch.__version__))
    for first,ref in [('base','pilot'),('second','repeat')]:
        base,original=json.loads(inputs[first]),json.loads(inputs[ref])
        seed=base['seed']
        h,tests,_,order=pair.data(seed)
        x=p.swapped.swap(h)
        tests['H']=p.swapped.swap(tests['H'])
        assert order['order']==previous['data'][str(seed)]['order']
        unused=x[WARM:2*WARM]
        assert te.digest(unused.cpu().numpy().tobytes())==previous['data'][str(seed)]['X']
        incoming=p.mix(g.cuda(),unused)
        for key in ('SG','GS'):
            state,prior,_=p.start(getattr(a,first),original,base,seed,key,x,tests)
            label=str(seed)+'-'+key
            control=previous['cases'][label]
            assert control['decision']['complete']
            report['cases'][label]=quarter(a,label,seed,control,state,prior,incoming,tests)
    judged=[case['decision']['passed'] for case in report['cases'].values() if case['role']=='G']
    assert len(judged)==3
    report['passed']=all(judged)
    if a.action=='run':
        te.save_json(a.out,report)
    else:
        assert report==json.loads((a.out/'summary.json').read_text())


def page(a):
    report=json.loads((a.out/'summary.json').read_text())
    original=(a.control/'summary.json').read_bytes()
    assert te.digest(original)==report['source']
    output=json.loads(original)['cases']
    for label,v in output.items():
        del v['arms']['redirect']
        v['arms']['quarter']=report['cases'][label]
        v['decision']=report['cases'][label]['decision']
    template=Path(__file__).with_name('quarter_parent.html.in').read_text()
    (a.out/'comparison.html').write_text(template.replace('__CASES__',json.dumps(output,allow_nan=False)))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['run','verify','page'])
    for name in ('base','second','pilot','repeat','control','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    args=cli.parse_args()
    if args.action=='page':
        page(args)
    else:
        experiment(args)
