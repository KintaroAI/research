"""F00040. Short visits to never-trained passages. One 128-target excerpt per update."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch

import fresh_excerpts as ex
import slow_return as slow
from slow_return import te, sv, win

POLICIES=('frozen','random','winner')


def setup(a):
    te.configure()
    data,tests,meta=ex.corpus()
    blocks,memory=(json.loads((p/'summary.json').read_text()) for p in (a.blocks,a.memory))
    assert memory['source']['blocks']==te.digest((a.blocks/'summary.json').read_bytes())
    assert memory['selected']=='excess'
    return ({k:torch.tensor(v,device='cuda',dtype=torch.long) for k,v in d.items()}
            for d in (data,tests)),meta,blocks,memory


def readout(nets,tests):
    result={}
    for k,rows in tests.items():
        values=[torch.stack([sv.predict(n,batch) for n in nets],dim=1) for batch in rows.split(32)]
        result[k]={k:float(x.mean()) for k,x in win.scores(torch.cat(values).cpu().numpy()).items()}
    return result


def fit(nets,opts,steps,row,choice=None):
    """choice=None uses only observed row loss. choice=0 or 1 ignores the loss."""
    errors=[]
    for net in nets:
        net.train()
        logits,_=net(row[:,:-1])
        errors.append(te.losses(logits,row[:,1:]))
    raw=torch.stack([e.detach() for e in errors],dim=1)
    branch=int(raw.double().sum(0).argmin()) if choice is None else int(choice)
    steps[branch]+=1
    opt=opts[branch]
    for group in opt.param_groups:
        group['lr']=.001*min(steps[branch]/64,1.)
    opt.zero_grad(set_to_none=True)
    errors[branch].mean().backward()
    torch.nn.utils.clip_grad_norm_(nets[branch].parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return raw,branch


def make_trace(raw,selected):
    raw=raw.cpu().numpy()
    result={k:x.reshape(len(raw),-1).mean(1) for k,x in win.scores(raw).items()}
    result.update(choice=np.asarray(selected),best=raw.astype(np.float64).sum(1).argmin(axis=1))
    return result


def labels(key,sources):
    # Only evaluation has these labels. Index 1 is the formerly stored skill.
    return np.array([int(k==key[0]) for k in sources])


def fail_fast(trace,control,ids):
    assert len(trace)==len(ids)
    return all(float((trace-control[:len(ids)])[ids==i].mean())>=.25 for i in (0,1))


def summarize(log,key,sources):
    n=len(log['routed'])
    target=labels(key,sources[:n])
    switch=np.flatnonzero(np.diff(target))+1
    spans=list(zip([0,*switch.tolist()],[*switch.tolist(),n]))
    result={'updates':n,'visits':len(spans),'total':float(log['routed'].mean())}
    for k in key:
        mask=target==int(k==key[0])
        result[k]=float(log['routed'][mask].mean())
    starts=np.concatenate([np.arange(i,min(i+8,j)) for i,j in spans])
    result['early']=float(log['routed'][starts].mean())
    for k in ('choice','best'):
        x=log[k]
        if (x<0).all():
            continue
        edges=set((np.flatnonzero(np.diff(x))+1).tolist())
        misses=[]
        for i,j in spans:
            matched=np.flatnonzero(x[i:j]==target[i])
            misses.append(int(matched[0]) if len(matched) else j-i)
        result[k]=dict(live=int((x==0).sum()),saved=int((x==1).sum()),
                       wrong=int((x!=target).sum()),changes=len(edges),
                       at_boundary=len(edges.intersection(switch.tolist())),
                       within=len(edges.difference(switch.tolist())),lag=misses)
    return result


def decision(arms):
    if not all(row['scores']['updates']==2*ex.ROWS for row in arms.values()):
        return dict(passed=False,early_stop=True)
    frozen,random,winner=[arms[k] for k in POLICIES]
    costs={k:v['routed']-frozen['after'][k]['routed'] for k,v in winner['after'].items()}
    rand_gain=random['scores']['total']-winner['scores']['total']
    frozen_gain=frozen['scores']['total']-winner['scores']['total']
    return dict(passed=rand_gain>=.03 and frozen_gain>0 and max(costs.values())<=.03,
                early_stop=False,random_gain=rand_gain,frozen_gain=frozen_gain,probe_costs=costs)


def run(a,key,policy,data,tests,blocks,memory,control):
    live,first,saved=sv.restore(a,key,blocks,memory)
    nets=live,saved.requires_grad_(True)
    opts=first,slow.slow_optimizer(saved)
    steps=[4096,0]
    before=readout(nets,tests)
    tape=ex.even_tape()
    sources=ex.visits(key)
    cursor={k:0 for k in key}
    traces,selected=[],[]
    for i,k in enumerate(sources):
        row=data[k][cursor[k]:cursor[k]+1]
        cursor[k]+=1
        if policy=='frozen':
            raw=torch.stack([sv.predict(net,row) for net in nets],dim=1)
            branch=-1
        else:
            raw,branch=fit(nets,opts,steps,row,tape[i] if policy=='random' else None)
        traces.append(raw)
        selected.append(branch)
        if i==511 and policy!='frozen':
            part=make_trace(torch.stack(traces),selected)
            if fail_fast(part['routed'],control,labels(key,sources[:512])):
                print('stopped at 512',key,policy,flush=True)
                break
    log=make_trace(torch.stack(traces),selected)
    score=summarize(log,key,sources)
    if policy=='winner':
        np.testing.assert_array_equal(log['best'],log['choice'])
    elif policy=='random':
        np.testing.assert_array_equal(log['choice'],tape[:len(traces)])
    after=readout(nets,tests)
    if policy=='frozen':
        assert before==after and steps==[4096,0]
    else:
        assert sum(steps)==4096+len(traces)
        for opt,t in zip(opts,steps):
            assert all(int(val['step'])==t for val in opt.state.values())
    state=[dict(model=net.state_dict(),opt=opt.state_dict(),step=t)
           for net,opt,t in zip(nets,opts,steps)]
    slow.write_check(a.out,f'{key}-{policy}',state,log,a.action=='verify')
    report=dict(scores=score,before=before,after=after,hashes=[te.model_hash(net) for net in nets])
    print(key,policy,score['updates'],score['total'],score.get('choice',{}).get('wrong'),flush=True)
    return report,log


def experiment(a):
    streams,meta,blocks,memory=setup(a)
    data,tests=streams
    if a.action=='run':
        if a.out.exists() and any(a.out.iterdir()):
            raise FileExistsError('Use an empty folder')
        a.out.mkdir(parents=True,exist_ok=True)
    result=dict(arms={},decisions={},data=meta,device=torch.cuda.get_device_name(),
                script=te.digest(Path(__file__).read_bytes()),torch=str(torch.__version__))
    for key in ('SG','GS'):
        arms={}
        control=None
        for policy in POLICIES:
            arms[policy],log=run(a,key,policy,data,tests,blocks,memory,control)
            if policy=='frozen':
                control=log['routed']
            else:
                assert log['routed'][0]==control[0]
                assert arms[policy]['before']==arms['frozen']['before']
        result['arms'][key]=arms
        result['decisions'][key]=decision(arms)
        print(key,result['decisions'][key],flush=True)
    if a.action=='run':
        te.save_json(a.out,result)
    else:
        assert result==json.loads((a.out/'summary.json').read_text())


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['run','verify','page'])
    for key in ('blocks','memory','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    args=cli.parse_args()
    if args.action=='page':
        from short_page import render
        render(args.out)
    else:
        experiment(args)
