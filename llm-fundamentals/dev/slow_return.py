"""F00039. Only slow the restart of the averaged branch."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import winner_learns as win
from winner_learns import sv, te, mw, text


def slow_optimizer(model):
    opt=te.optimizer(model)

    def scale(opt,args,kwargs):
        # fit writes the ordinary warm-up rate afresh on every selected step.
        for group in opt.param_groups:
            group['lr'] *= .1

    opt.register_step_pre_hook(scale)
    return opt


def compare(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a.cpu(),b.cpu())
    elif isinstance(a, dict):
        assert a.keys()==b.keys()
        for key,value in a.items():
            compare(value,b[key])
    elif isinstance(a, (list,tuple)):
        for x,y in zip(a,b,strict=True):
            compare(x,y)
    else:
        assert a==b


def write_check(out, name, state, trace, verify):
    model,log = out/f'{name}.pt',out/f'{name}.npz'
    if verify:
        compare(state,torch.load(model,map_location='cpu',weights_only=True))
        with np.load(log) as read:
            assert set(read.files)==set(trace)
            for k,v in trace.items():
                np.testing.assert_array_equal(v,read[k])
    else:
        torch.save(state,model)
        np.savez(log,**trace)


def run(a,key,arm,blocks,memory,data,tests,order,prior):
    name=key+'-'+arm
    live,first,saved=sv.restore(a,key,blocks,memory)
    nets=live,saved.requires_grad_(True)
    opts=first,slow_optimizer(saved)
    steps=[4096,0]
    cursors={k:2048 for k in key}
    offsets=torch.arange(te.T+1,device='cuda')
    held={'0':win.probe(nets,tests)}
    traces,who=[],[]
    for step,k in enumerate(sv.labels(key,arm=='return'),1):
        sample=data[k][order[k][cursors[k],:,None]+offsets].long()
        cursors[k]+=1
        raw,winner=win.fit(nets,opts,steps,sample)
        if winner:
            assert abs(opts[1].param_groups[0]['lr']-.0001*min(1.,steps[1]/64))<1e-12
        traces.append(raw)
        who.append(winner)
        if step in sv.CHECK:
            held[str(step)]=win.probe(nets,tests)
    raw=torch.stack(traces).cpu().numpy()
    who=np.asarray(who)
    np.testing.assert_array_equal(who,raw.astype(np.float64).sum(1).argmin(axis=1))
    ref=prior['arms'][key][arm]
    trace={k:x.reshape(len(who),-1).mean(1) for k,x in win.scores(raw).items()}
    with np.load(a.prior/f'{name}.npz') as prev, np.load(a.visits/f'{name}.npz') as visit:
        np.testing.assert_array_equal(prev['keep'],visit['fixed'])
        trace.update(keep=visit['fixed'],ordinary=prev['routed'])
        until=int(np.flatnonzero(who)[0]+1) if who.any() else len(who)
        np.testing.assert_array_equal(trace['routed'][:until],prev['routed'][:until])
        np.testing.assert_array_equal(who[:until],prev['winner'][:until])
        if np.array_equal(prev['winner'],who):
            np.testing.assert_array_equal(trace['live'],prev['live'])
            assert te.model_hash(live)==ref['hashes'][0]
    assert trace['ordinary'][173:].mean()==ref['both']['routed']
    for tick,fields in held.items():
        for k,v in fields.items():
            match=ref['probes'][tick][k]
            if int(tick)<until or not who.any():
                assert v['routed']==match['routed']
            v.update(keep=match['keep'],ordinary=match['routed'])
    state=[dict(model=n.state_dict(),opt=o.state_dict(),step=t)
           for n,o,t in zip(nets,opts,steps)]
    if not who.any():
        compare(state,torch.load(a.prior/f'{name}.pt',map_location='cpu',weights_only=True))
    write_check(a.out,name,state,dict(winner=who,**trace),a.action=='verify')
    segments=dict(warm=(0,173),first=(173,430),second=(430,747),all=(0,747))
    traffic={k:win.traffic(who[i:j]) for k,(i,j) in segments.items()}
    segments.update(first8=(173,181),second8=(430,438),both=(173,747))
    result=dict(probes=held,hashes=[te.model_hash(n) for n in nets],steps=steps,traffic=traffic,
                **{k:sv.means(trace,i,j) for k,(i,j) in segments.items()})
    print(name,traffic['all'],result['both'],flush=True)
    return result


def experiment(a):
    te.configure()
    train,probes,meta=text.corpora()
    data,tests,_=mw.models(train,probes)
    blocks,memory,visits,prior=(json.loads((d/'summary.json').read_text())
                                for d in (a.blocks,a.memory,a.visits,a.prior))
    assert memory['source']['blocks']==te.digest((a.blocks/'summary.json').read_bytes())
    assert meta==visits['data']==prior['data']
    assert visits['script']==te.digest(Path(sv.__file__).read_bytes())
    assert prior['script']==te.digest(Path(win.__file__).read_bytes())
    order={k:te.starts(len(train[k]),4096,te.SEED+i).cuda() for i,k in enumerate(mw.SOURCES)}
    assert {k:te.digest(v[:2048].cpu().numpy().tobytes()) for k,v in order.items()}==blocks['order']
    if a.action=='run':
        if a.out.exists() and any(a.out.iterdir()):
            raise FileExistsError('Use an empty folder')
        a.out.mkdir(parents=True,exist_ok=True)
    report=dict(arms={},decisions={},data=meta,device=torch.cuda.get_device_name(),
                script=te.digest(Path(__file__).read_bytes()),torch=str(torch.__version__))
    for key in ('SG','GS'):
        arms={arm:run(a,key,arm,blocks,memory,data,tests,order,prior) for arm in ('control','return')}
        assert arms['control']['probes']['173']==arms['return']['probes']['173']
        report['arms'][key]=arms
        report['decisions'][key]=win.choose(arms['return'],arms['control'])
        print(key,report['decisions'][key],flush=True)
    if a.action=='run':
        te.save_json(a.out,report)
    else:
        assert report==json.loads((a.out/'summary.json').read_text())


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['run','verify','page'])
    for key in ('blocks','memory','visits','prior','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    args=cli.parse_args()
    if args.action=='page':
        from slow_page import render
        render(args.out)
    else:
        experiment(args)
