"""F00053. Extend the novel period by one pass without touching the old source."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import recruit as rc
from recruit import te, st, ex, slow, ma

EXTRA = 6144
END = rc.NOVEL + EXTRA
FINAL = END + 8*rc.SPAN
POINTS = (rc.NOVEL, rc.NOVEL+512, rc.NOVEL+2048, END, FINAL)


def novel_order(length, key):
    assert length==EXTRA*te.T+1
    start = te.starts(length,EXTRA//te.BATCH,te.SEED+'SG'.index(key[1])).flatten()
    assert torch.equal(start.sort().values,torch.arange(0,length-1,te.T))
    return start


def extend(key):
    for i,(source,j) in enumerate(rc.stream(key)):
        if i==rc.NOVEL:
            for extra in range(EXTRA):
                yield key[1],extra,True
        yield source,j,False


def check_prefix(a,key,kind,trace,selected,prior,probe,hashes,reference):
    log=st.make_trace(torch.stack(trace),selected)
    log['total']=np.r_[prior,log['routed']]
    with np.load(a.base/f'{key}-{kind}.npz') as src:
        for k,values in log.items():
            np.testing.assert_array_equal(src[k][:len(values)],values)
    assert reference['probes']['512']==probe and reference['hashes']['512']==hashes


def costs(test,before,first,fixed,key):
    return dict(damage=rc.gain(test,before,key[0]),acquisition=rc.gain(first,test,key[1]),
                novel_cost=rc.gain(test,fixed,key[1]))


def abort(kind,measure):
    if kind=='fixed':
        return min(measure['acquisition'].values()) < -.15
    return max((*measure['damage'].values(),*measure['novel_cost'].values()))>.15


def decision(results):
    if 'winner' not in results or any(v['end']!=FINAL for v in results.values()):
        return dict(passed=False,stopped=True)
    fixed,winner=results['fixed'],results['winner']
    gain=fixed['returns']['live']-winner['returns']['routed']
    difference=fixed['returns']['routed']-winner['returns']['routed']
    before=winner['tests'][str(END)]
    checks=[before,winner['tests'][str(FINAL)]]
    worst=max(max(v[f].values()) for v in checks for f in ('damage','novel_cost'))
    acquire=min(before['acquisition'].values())
    return dict(stopped=False,passed=worst<=.03 and acquire>=.1 and gain>=.03,
                largest_cost=worst,least_gain=acquire,single_gain=gain,paired_gain=difference,
                old_margin_met=difference>=.03)


def run(a,key,kind,ref,data,extra,tests,control):
    split=ref['detections'][key]
    assert split['autonomous']
    delay=split['delay']
    state=torch.load(a.base/f'{key}-fork.pt',map_location='cuda',weights_only=True)
    nets,opts,steps=rc.restore(state)
    assert steps==[2048+rc.PREFIX+delay,0]
    before=ref['controls'][key[0]]['before']
    reference=ref['arms'][key][kind]
    with np.load(a.base/f'{key}-fork.npz') as f:
        prior=f['cost']
        assert len(prior)==delay
    observations,selected=[],[]
    probes,tests_at,weights,writes={},{},{},{}
    for i,(source,j,appended) in enumerate(extend(key),1):
        if i<=delay:
            continue
        row=extra[j:j+1] if appended else data[source][j:j+1]
        raw,which=st.fit(nets,opts,steps,row,rc.allocation(kind))
        assert abs(opts[which].param_groups[0]['lr']-.0001*min(1.,steps[which]/64))<1e-12
        observations.append(raw)
        selected.append(which)
        if i in POINTS:
            index=str(i)
            current=st.readout(nets,tests)
            probes[index]=current
            writes[index]=list(steps)
            weights[index]=[te.model_hash(net) for net in nets]
            if i==rc.NOVEL:
                check_prefix(a,key,kind,observations,selected,prior,current,weights[index],reference)
            benchmark=control['probes'][index] if control else current
            stats=costs(current,before,probes['512'],benchmark,key)
            tests_at[index]=stats
            print(key,kind,i,steps,stats,flush=True)
            if i<FINAL and abort(kind,stats):
                break
    log=st.make_trace(torch.stack(observations),selected)
    log['total']=np.r_[prior,log['routed']]
    assert len(log['total'])==i and sum(steps)==2048+rc.PREFIX+i
    assert all(np.isfinite(v).all() for v in log.values())
    np.testing.assert_array_equal(log['choice'], log['best'] if kind=='winner' else np.zeros_like(log['choice']))
    for opt,n in zip(opts,steps):
        assert all(int(v['step'])==n for v in opt.state.values())
    if kind=='fixed':
        assert len({h[1] for h in weights.values()})==1
    state=[dict(model=m.state_dict(),opt=o.state_dict(),step=n) for m,o,n in zip(nets,opts,steps)]
    slow.write_check(a.out,key+'-'+kind,state,log,a.action=='verify')

    def portion(lo,hi):
        v=slice(lo-delay,hi-delay)
        z=log['choice'][v]
        return {**{k:float(log[k][v].mean()) for k in ('routed','live','saved')},
                'saved_updates':int(z.sum()),'best_saved':int(log['best'][v].sum()),
                'switches':int(np.count_nonzero(np.diff(z))),'length':len(z)}
    r=dict(probes=probes,tests=tests_at,hashes=weights,steps=writes,end=i,
           added=portion(rc.NOVEL,min(i,END)))
    if i==FINAL:
        r['returns']=portion(END,FINAL)
        r['visits']=[portion(j,j+64) for j in range(END,FINAL,64)]
    return r


def experiment(a):
    te.configure()
    ref=json.loads((a.base/'summary.json').read_text())
    assert te.digest(Path(rc.__file__).read_bytes())==ref['script']
    train,_,meta=ma.text.corpora()
    streams,held,source=ex.corpus()
    assert source['base']==meta and source==ref['data']
    data,tests=({k:torch.tensor(v,dtype=torch.long,device='cuda') for k,v in group.items()}
                for group in (streams,held))
    if a.action=='run':
        if a.out.exists() and any(a.out.iterdir()):
            raise FileExistsError('Use an empty folder')
        a.out.mkdir(parents=True,exist_ok=True)
    report=dict(arms={},decisions={},data=source,source=te.digest((a.base/'summary.json').read_bytes()),
                order={},script=te.digest(Path(__file__).read_bytes()),before=ref['controls'],
                device=torch.cuda.get_device_name(),torch=str(torch.__version__))
    for key in ('SG','GS'):
        k=key[1]
        order=novel_order(len(train[k]),key)
        report['order'][key]=te.digest(order.numpy().tobytes())
        all_rows=torch.tensor(list(train[k]),device='cuda',dtype=torch.long)
        extra=all_rows[order.cuda()[:,None]+torch.arange(129,device='cuda')]
        arms={}
        for kind in ('fixed','winner'):
            arms[kind]=run(a,key,kind,ref,data,extra,tests,arms.get('fixed'))
            if arms[kind]['end']!=FINAL:
                break
        report['arms'][key]=arms
        report['decisions'][key]=decision(arms)
        print(key,report['decisions'][key],flush=True)
    report['passed']=all(v['passed'] for v in report['decisions'].values())
    if a.action=='run':
        te.save_json(a.out,report)
    else:
        assert json.loads((a.out/'summary.json').read_text())==report


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['run','verify','page'])
    for arg in ('out','base'):
        cli.add_argument('--'+arg,type=Path,required=True)
    args=cli.parse_args()
    if args.action=='page':
        from absence_page import render
        render(args.out)
    else:
        experiment(args)
