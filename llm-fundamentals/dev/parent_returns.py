"""F00089. Can a returning skill usefully update a protected parent?"""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

import third_branch as fork
from third_branch import te, pair, st, slow, cold, bg, swapped
from copy_window import recent

MODES=('live','redirect','skip')
WARM=512
VISIT=64
LABELS=('G'*VISIT+'X'*VISIT)*8
ORDER=(2,0,1)


def stories():
    """Training material only. Reserve data are used solely to reject duplicate training blocks."""
    ex=pair.ex
    mt=ex.mt
    train,probe,_=mt.corpora()
    earlier,tests,_=ex.corpus()
    seen={f'{name}-{k}':v for name,subset in [('old',train),('probe',probe)]
          for k,v in subset.items()}
    seen.update({k:v.tobytes() for k,v in tests.items() if k.startswith('end')})
    for i,k in enumerate('SG'):
        shuffle=np.random.default_rng(2740+i).permutation(ex.ROWS)
        raw=earlier[k][np.argsort(shuffle)].tobytes()
        assert te.digest(raw)==ex.CHECK[k]
        seen['visits-'+k]=raw
    for name,source in [('train',train),('probe',probe)]:
        seen['X-'+name]=source['H'].translate(swapped.TABLE)
    raw=mt.stories('data03',15000)['G']
    selected,changes=mt.clean_probe(raw,seen,WARM*te.T+1)
    ex.verify('fresh-G',selected,seen)
    starts=te.starts(len(selected),WARM//te.BATCH,2903).flatten()
    assert torch.equal(starts.sort().values,torch.arange(0,len(selected)-1,te.T))
    rows=torch.tensor(list(selected))[starts[:,None]+torch.arange(te.T+1)]
    return rows,dict(source=te.digest(raw),selected=te.digest(selected),size=len(selected),
                     clean=changes,order=te.digest(starts.numpy().tobytes()))


def mix(g,x):
    assert g.shape==x.shape==(WARM,te.T+1)
    items=torch.stack((g.reshape(-1,VISIT,te.T+1),x.reshape(-1,VISIT,te.T+1)),1)
    seq=items.reshape(-1,te.T+1)
    assert len(seq)==len(LABELS)
    for tag,original in [('G',g),('X',x)]:
        assert torch.equal(seq[[i for i,k in enumerate(LABELS) if k==tag]],original)
    return seq


def start(folder,reference,base,seed,key,x,tests):
    # Recover the posterior as well as weights. No return starts from a uniform prior.
    arm=reference['arms'][key]
    nets,opts,steps=pair.restore(folder/(key+'-winner.pt'),base['arms'][key]['winner'],seed)
    monitor=bg.Gate()
    for score in bg.read(folder,key):
        monitor.observe(score)
    assert monitor.first is None
    early,later,selected=[],[],[]
    parent=None
    for i,row in enumerate(x[:WARM],1):
        if parent is None:
            loss,who=st.fit(nets,opts,steps,row[None])
            cold.rate(opts[who],steps[who])
            early.append(loss)
            monitor.observe(min(fork.logits_cost(loss).mean(0)))
            if monitor.first:
                parent=recent(early)
                assert parent==arm['split']['parent'] and i==arm['split']['at']
                fork.clone_from(nets,opts,steps,parent)
        else:
            loss,who=fork.tick(nets,opts,steps,row[None])
            later.append(loss)
        selected.append(who)
    point=arm['at'][str(WARM)]
    pair.clocks(opts,steps)
    assert point['clocks']==steps and point['hashes']==[te.model_hash(m) for m in nets]
    assert point['probes']==fork.probes(nets,tests)
    recording=fork.trace(early,later,selected,parent)
    cost=fork.logits_cost(torch.stack(later)).reshape(-1,3)
    _,p=fork.three(np.vstack([cost,np.zeros((1,3))]),recording['initial_mass'])
    assert parent not in selected[len(early):]
    return fork.model_state(nets,opts,steps),p[-1].copy(),recording


def restore(state,seed):
    nets,opts,steps=[],[],[]
    for saved in state:
        net=te.Model(200,0,seed).cuda()
        net.load_state_dict(saved['model'])
        opt=slow.slow_optimizer(net)
        # load_state_dict may share optimizer storage on the same device.
        opt.load_state_dict(deepcopy(saved['opt']))
        nets.append(net)
        opts.append(opt)
        steps.append(saved['step'])
    pair.clocks(opts,steps)
    slow.compare(fork.model_state(nets,opts,steps),state)
    return nets,opts,steps


def choose(costs,parent,mode):
    assert mode in MODES and parent in (0,1)
    best=min(ORDER,key=lambda j:costs[j])
    if mode=='live' or best!=parent:
        return best,best
    if mode=='skip':
        return best,-1
    return best,min((j for j in ORDER if j!=parent),key=lambda j:costs[j])


def update(nets,opts,steps,row,parent,mode):
    losses=[]
    for net in nets:
        net.train()
        raw,_=net(row[:,:-1])
        losses.append(te.losses(raw,row[:,1:]))
    values=torch.stack([v.detach() for v in losses],1)
    best,j=choose(values.double().sum(0).tolist(),parent,mode)
    if j>=0:
        steps[j]+=1
        opt=opts[j]
        for group in opt.param_groups:
            group['lr']=.001*min(steps[j]/64,1.)
        opt.zero_grad(set_to_none=True)
        losses[j].mean().backward()
        torch.nn.utils.clip_grad_norm_(nets[j].parameters(),1.,error_if_nonfinite=True)
        opt.step()
        cold.rate(opt,steps[j])
    return values,best,j


def scores(trace,n):
    assert n%128==0
    mask=np.array(list(LABELS[:n]))
    loss=trace['routed'][:n]
    return dict(overall=float(loss.mean()),G=float(loss[mask=='G'].mean()),X=float(loss[mask=='X'].mean()),
                updates=int((trace['choice'][:n]>=0).sum()))


def assess(row,before):
    change={k:v['routed']-before[k]['routed'] for k,v in row.items()}
    return dict(change=change,worst=max(change.values()),probes=row)


def arm(a,label,state,seed,parent,mode,initial,seq,prior,tests):
    nets,opts,steps=restore(state,seed)
    losses,leads,chosen,at=[],[],[],{}
    for i,row in enumerate(seq,1):
        loss,leader,recipient=update(nets,opts,steps,row[None],parent,mode)
        losses.append(loss)
        leads.append(leader)
        chosen.append(recipient)
        if i in (128,len(seq)):
            pair.clocks(opts,steps)
            at[str(i)]=assess(fork.probes(nets,tests),initial)
            if at[str(i)]['worst']>.15:
                break
    if mode!='live':
        assert parent not in chosen
        slow.compare(fork.model_state(nets,opts,steps)[parent],state[parent])
    assert steps==[entry['step']+chosen.count(j) for j,entry in enumerate(state)]
    raw=fork.logits_cost(torch.stack(losses))
    means=raw.mean(1)
    expected=means[:,ORDER].argmin(1)
    np.testing.assert_array_equal(leads,np.asarray(ORDER)[expected])
    if mode=='live':
        assert leads==chosen
    if mode=='redirect':
        eligible=[j for j in ORDER if j!=parent]
        np.testing.assert_array_equal(chosen,np.array(eligible)[means[:,eligible].argmin(1)])
    if mode=='skip':
        assert chosen==[j if j!=parent else -1 for j in leads]
    # These scores use the posterior carried from the warm path, before the next observation.
    routed,weights=fork.three(raw.reshape(-1,3),prior)
    np.testing.assert_array_equal(weights[0],prior)
    trace=dict(routed=routed.reshape(i,te.T).mean(1),losses=means,choice=np.array(chosen),
               leader=np.array(leads),priors=weights.reshape(i,te.T,3)[:,0,:])
    assert all(np.isfinite(z).all() for z in trace.values())
    slow.write_check(a.out,label+'-'+mode,fork.model_state(nets,opts,steps),trace,a.action=='verify')
    for tick,point in at.items():
        point['scores']=scores(trace,int(tick))
    visits=[]
    for j in range(0,i,VISIT):
        sl=slice(j,j+VISIT)
        visits.append(dict(source=LABELS[j],updates=[chosen[sl].count(k) for k in range(3)],
                           skipped=chosen[sl].count(-1),leads=leads[sl].count(parent),
                           loss=float(trace['routed'][sl].mean())))
    print(label,mode,i,at[str(i)]['scores'],at[str(i)]['worst'],flush=True)
    return dict(end=i,at=at,visits=visits,steps=steps,hashes=[te.model_hash(net) for net in nets]),trace


def compare(results):
    length=min(v['end'] for v in results.values())
    points={m:v['at'][str(length)] for m,v in results.items()}
    live=points['live']['scores']
    gains={m:{k:p['scores'][k]-live[k] for k in ('overall','G','X')}
           for m,p in points.items() if m!='live'}
    complete=length==len(LABELS)
    successful=complete and min(x['overall'] for x in gains.values())>=.01 and points['live']['worst']<=.03
    return dict(common=length,gains=gains,passed=successful,complete=complete,
                skipped=length-points['skip']['scores']['updates'],
                inexpensive=complete and gains['skip']['overall']<=.01 and points['skip']['scores']['updates']<length)


def episode(a,label,folder,base,prior_path,ref,seed,key,x,seq,tests):
    state,prior,recording=start(folder,ref,base,seed,key,x,tests)
    with np.load(prior_path/(key+'.npz')) as z:
        for name,v in recording.items():
            old=z[name]
            np.testing.assert_array_equal(old if name=='initial_mass' else old[:len(v)],v)
    arm0=ref['arms'][key]
    parent=arm0['split']['parent']
    start_scores=arm0['at'][str(WARM)]['probes']
    story=int(arm0['initial']['old-G']['saved']<arm0['initial']['old-G']['live'])
    output={}
    logs={}
    for mode in MODES:
        output[mode],logs[mode]=arm(a,label,state,seed,parent,mode,start_scores,seq,prior,tests)
    # No policy distinction is allowed up to and including the first parent win.
    n=min(v['end'] for v in output.values())
    pivot=np.flatnonzero(logs['live']['leader'][:n]==parent)
    shared=int(pivot[0])+1 if len(pivot) else n
    for mode in ('skip','redirect'):
        for f in ('losses','routed','priors','leader'):
            np.testing.assert_array_equal(logs['live'][f][:shared],logs[mode][f][:shared])
    return dict(seed=seed,order=key,parent=parent,role='G' if parent==story else 'S',
                initial=start_scores,prior=prior.tolist(),shared=shared,arms=output,decision=compare(output))


def experiment(a):
    te.configure()
    if a.action=='run':
        a.out.mkdir(exist_ok=True,parents=True)
        if any(a.out.iterdir()):
            raise FileExistsError('Choose an empty folder')
    inputs={k:(getattr(a,k)/'summary.json').read_bytes() for k in ('base','second','pilot','repeat')}
    sha={k:te.digest(v) for k,v in inputs.items()}
    g,metadata=stories()
    source=g.cuda()
    report=dict(source=sha,data=metadata,script=te.digest(Path(__file__).read_bytes()),cases={},
                torch=str(torch.__version__),device=torch.cuda.get_device_name())
    for first,prior in [('base','pilot'),('second','repeat')]:
        base=json.loads(inputs[first])
        ref=json.loads(inputs[prior])
        assert ref['passed'] and ref['source']['base']==sha[first]
        seed=ref['seed']
        assert seed==base['seed']
        h,tests,_,order=pair.data(seed)
        x=swapped.swap(h)
        tests['H']=swapped.swap(tests['H'])
        if prior=='repeat':
            assert order==ref['data']
        else:
            assert seed==2701 and order['order']!=json.loads(inputs['repeat'])['data']['order']
        report['data'][str(seed)]=dict(order=order['order'],X=te.digest(x[WARM:2*WARM].cpu().numpy().tobytes()))
        seq=mix(source,x[WARM:2*WARM])
        for key in ('SG','GS'):
            label=str(seed)+'-'+key
            report['cases'][label]=episode(a,label,getattr(a,first),base,getattr(a,prior),
                                           ref,seed,key,x,seq,tests)
    selected=[v['decision'] for v in report['cases'].values() if v['role']=='G']
    assert len(selected)==3
    report['passed']=all(d['passed'] for d in selected)
    if a.action=='run':
        te.save_json(a.out,report)
    else:
        assert report==json.loads((a.out/'summary.json').read_text())


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['run','verify','page'])
    for name in ('base','second','pilot','repeat','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    args=cli.parse_args()
    if args.action=='page':
        tmpl=Path(__file__).with_name('parent_returns.html.in').read_text()
        result=json.loads((args.out/'summary.json').read_text())
        (args.out/'comparison.html').write_text(tmpl.replace('__CASES__',json.dumps(result['cases'],allow_nan=False)))
    else:
        experiment(args)
