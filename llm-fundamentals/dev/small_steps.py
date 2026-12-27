"""F00041. Same 32 visits. Reduce the inherited learner's rate by ten."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import short_returns as st
from short_returns import slow, sv, te, ex


def slow_resume(live, first):
    opt=slow.slow_optimizer(live)
    opt.load_state_dict(first.state_dict())
    return opt


def session(a,key,policy,data,tests,blocks,memory,control,previous):
    name=f'{key}-{policy}'
    live,first,saved=sv.restore(a,key,blocks,memory)
    nets=live,saved.requires_grad_(True)
    opts=slow_resume(live,first),slow.slow_optimizer(saved)
    steps=[4096,0]
    before=st.readout(nets,tests)
    assert previous['before']==before
    tape=ex.even_tape()
    sources=ex.visits(key)
    cursor={k:0 for k in key}
    traces,selected=[],[]
    for i,k in enumerate(sources):
        row=data[k][cursor[k]:cursor[k]+1]
        cursor[k]+=1
        raw,branch=st.fit(nets,opts,steps,row,tape[i] if policy=='random' else None)
        assert abs(opts[branch].param_groups[0]['lr']-.0001*min(1.,steps[branch]/64))<1e-12
        traces.append(raw)
        selected.append(branch)
        if i==511:
            part=st.make_trace(torch.stack(traces),selected)
            if st.fail_fast(part['routed'],control,st.labels(key,sources[:512])):
                break
    log=st.make_trace(torch.stack(traces),selected)
    score=st.summarize(log,key,sources)
    n=len(traces)
    np.testing.assert_array_equal(log['choice'],log['best'] if policy=='winner' else tape[:n])
    with np.load(a.prior/f'{name}.npz') as same:
        # No changes are possible before the live model's first update.
        until=int(np.flatnonzero(same['choice']==0)[0])+1
        for field,v in log.items():
            np.testing.assert_array_equal(v[:until],same[field][:until])
        assert log['routed'][0]==control[0]
        assert float(same['routed'].mean())==previous['scores']['total']
        if np.array_equal(log['choice'],same['choice']):
            assert te.model_hash(saved)==previous['hashes'][1]
    assert sum(steps)==4096+n
    for opt,t in zip(opts,steps):
        assert all(int(val['step'])==t for val in opt.state.values())
    state=[dict(model=net.state_dict(),opt=opt.state_dict(),step=t)
           for net,opt,t in zip(nets,opts,steps)]
    slow.write_check(a.out,name,state,log,a.action=='verify')
    report=dict(scores=score,before=before,after=st.readout(nets,tests),
                hashes=[te.model_hash(net) for net in nets])
    print(key,policy,n,score['total'],score['choice']['wrong'],flush=True)
    return report


def experiment(a):
    streams,meta,blocks,memory=st.setup(a)
    data,tests=streams
    old=json.loads((a.prior/'summary.json').read_text())
    assert old['data']==meta and old['script']==te.digest(Path(st.__file__).read_bytes())
    if a.action=='run':
        if a.out.exists() and any(a.out.iterdir()):
            raise FileExistsError('Use an empty folder')
        a.out.mkdir(parents=True,exist_ok=True)
    report=dict(arms={},decisions={},data=meta,device=torch.cuda.get_device_name(),
                script=te.digest(Path(__file__).read_bytes()),torch=str(torch.__version__),
                rules='Both trainable models now peak at 0.0001. Random assigns updates by a balanced tape. Winner uses the better likelihood after all 128 targets. Frozen updates neither model.')
    for key in ('SG','GS'):
        previous=old['arms'][key]
        frozen,log=st.run(a,key,'frozen',data,tests,blocks,memory,None)
        assert frozen==previous['frozen']
        with np.load(a.prior/f'{key}-frozen.npz') as baseline:
            for field,v in log.items():
                np.testing.assert_array_equal(v,baseline[field])
        arms={'frozen':frozen}
        for kind in ('random','winner'):
            arms[kind]=session(a,key,kind,data,tests,blocks,memory,log['routed'],previous[kind])
        report['arms'][key]=arms
        report['decisions'][key]=st.decision(arms)
        print(key,report['decisions'][key],flush=True)
    if a.action=='run':
        te.save_json(a.out,report)
    else:
        assert report==json.loads((a.out/'summary.json').read_text())


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['run','verify','page'])
    for key in ('blocks','memory','prior','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    args=cli.parse_args()
    if args.action=='page':
        from short_page import render
        render(args.out,'Two small learning rates','F00041')
    else:
        experiment(args)
