"""F00051. Rebuild the long-block and interleaved learners with another seed."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import numpy as np
import torch

import average_alarm as aa
import one_or_two as one
from one_or_two import ex, slow, st, sv, te

SEED = 2751
STEPS = 2048
ORDERS = ('SG','GS')
BRANCHES = ('frozen','random','winner','blocked','joint')


def schedule(kind, size=STEPS):
    if kind=='joint':
        return [('SG'[j],i) for i in range(size) for j in (0,1)]
    assert kind in ORDERS
    return [(k,i) for k in kind for i in range(size)]


def fresh(rows):
    return {k:rows[k][np.random.default_rng(SEED+2+i).permutation(ex.ROWS)]
            for i,k in enumerate('SG')}


def tape():
    return np.random.default_rng(SEED+4).permutation(np.repeat([0,1],ex.ROWS))


def build(a, kind, train, order, tests):
    live = te.Model(200,0,SEED).cuda()
    initial = te.model_hash(live)
    opt = te.optimizer(live)
    track = aa.Average(live) if kind!='joint' else None
    offsets = torch.arange(129,device='cuda')
    values, milestones = [], {}
    for step,(k,i) in enumerate(schedule(kind),1):
        row = train[k][order[k][i,:,None]+offsets].long()
        observed = aa.ma.update(live,opt,row,step)
        values.append(observed)
        if track:
            track.tick(live,observed)
        if step in (512,2048,4096):
            milestones[str(step)] = one.probe(live,tests)
            print('pretrain',kind,step,[round(v['routed'],5) for v in milestones[str(step)].values()],flush=True)
    assert all(int(v['step'])==4096 for v in opt.state.values())
    signals = np.asarray(values)
    assert np.isfinite(signals).all()
    alarm = aa.ma.audit_signal(signals[:,1]) if track else None
    if track:
        actual=track.alarms[1].first
        assert (actual is None)==(alarm is None)
        if actual:
            assert all(abs(alarm[k]-actual[k])<1e-9 for k in actual)
            del alarm['saved']  # The stored average is from the crossing itself.
    timely = not track or bool(alarm and 2049<=alarm['step']<=2056)
    ready = max(v['routed'] for v in milestones['4096'].values())<=4.5
    state = dict(model=live.state_dict(),opt=opt.state_dict(),step=4096,
                 saved=track.saved.get('excess') if track else None)
    slow.write_check(a.out,kind+'-start',state,dict(signals=signals),a.action=='verify')
    report = dict(alarm=alarm,timely=timely,ready=ready,initial=initial,
                  model=te.model_hash(live),milestones=milestones)
    print(kind,alarm,flush=True)
    return report,state


def restore(state, pair):
    live = te.Model(200,0,SEED).cuda()
    live.load_state_dict(state['model'])
    opt = slow.slow_optimizer(live)
    opt.load_state_dict(deepcopy(state['opt']))
    nets, opts, steps = [live],[opt],[4096]
    if pair:
        saved = te.Model(200,0,SEED).cuda()
        saved.load_state_dict(state['saved'])
        nets.append(saved)
        opts.append(slow.slow_optimizer(saved))
        steps.append(0)
    return nets,opts,steps


def arm(a, key, kind, data, tests, state, control):
    pair = kind in ('frozen','random','winner')
    nets, opts, steps = restore(state,pair)
    probe = lambda:st.readout(nets,tests) if pair else one.probe(nets[0],tests)
    before = probe()
    tape_ids = tape()
    cursor = {'S':0,'G':0}
    trace, choice = [], []
    sources = ex.visits(key)
    for i,source in enumerate(sources):
        j = cursor[source]
        row = data[source][j:j+1]
        cursor[source] += 1
        if kind=='frozen':
            raw = torch.stack([sv.predict(net,row) for net in nets],dim=1)
            branch = -1
        else:
            selected = None if kind=='winner' else int(tape_ids[i]) if kind=='random' else 0
            raw,branch = st.fit(nets,opts,steps,row,selected)
            assert abs(opts[branch].param_groups[0]['lr']-.0001*min(1.,steps[branch]/64))<1e-12
        trace.append(raw)
        choice.append(branch)
        if i==511 and kind!='frozen':
            logs = scores(trace,choice,pair)
            if st.fail_fast(logs['routed'],control,st.labels(key,sources[:512])):
                break
    log = scores(trace,choice,pair)
    stats = st.summarize(log,key,sources)
    if kind=='winner':
        np.testing.assert_array_equal(log['choice'],log['best'])
    elif kind=='random':
        np.testing.assert_array_equal(log['choice'],tape_ids[:len(choice)])
    after = probe()
    if kind=='frozen':
        assert before==after and steps==[4096,0]
    else:
        assert sum(steps)==4096+len(choice)
    for step,opt in zip(steps,opts):
        assert all(int(v['step'])==step for v in opt.state.values())
    end = [dict(model=m.state_dict(),opt=o.state_dict(),step=i) for m,o,i in zip(nets,opts,steps)]
    slow.write_check(a.out,f'{key}-{kind}',end,log,a.action=='verify')
    report=dict(scores=stats,before=before,after=after,steps=steps,hashes=[te.model_hash(n) for n in nets])
    print(key,kind,len(choice),stats['total'],stats.get('choice',{}).get('wrong'),flush=True)
    return report,log


def scores(trace,choice,pair):
    raw=torch.stack(trace)
    if pair:
        return st.make_trace(raw,choice)
    empty=np.full(len(trace),-1)
    single=raw[:,:,0].double().cpu().numpy().mean(1)/math.log(2)
    assert np.isfinite(single).all()
    return dict(routed=single,choice=empty,best=empty)


def decisions(arms):
    primary = st.decision({k:arms[k] for k in ('frozen','random','winner')})
    if arms['winner']['scores']['updates']<2048:
        return dict(primary=primary,singles={k:dict(passed=False,stopped=True) for k in ('blocked','joint')})
    return dict(primary=primary,singles={k:one.paired(arms[k],arms['winner']) for k in ('blocked','joint')})


def experiment(a):
    te.configure()
    source,_,meta=aa.text.corpora()
    rows,tests,extra=ex.corpus()
    assert extra['base']==meta
    rows=fresh(rows)
    if a.action=='run':
        if a.out.exists() and any(a.out.iterdir()):
            raise FileExistsError('Use an empty folder')
        a.out.mkdir(parents=True,exist_ok=True)
    report=dict(seed=SEED,source=extra,script=te.digest(Path(__file__).read_bytes()),
                device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                rows={k:te.digest(v.tobytes()) for k,v in rows.items()},
                tape=te.digest(tape().tobytes()),pretrain={},arms={},decisions={})
    data,tests=({k:torch.tensor(v,device='cuda',dtype=torch.long) for k,v in d.items()}
                for d in (rows,tests))
    train={k:torch.tensor(list(source[k]),dtype=torch.uint8,device='cuda') for k in 'SG'}
    order={k:te.starts(len(source[k]),STEPS,SEED+i).cuda() for i,k in enumerate('SG')}
    report['order']={k:te.digest(v.cpu().numpy().tobytes()) for k,v in order.items()}
    states={}
    pre=report['pretrain']
    for kind in (*ORDERS,'joint'):
        pre[kind],states[kind]=build(a,kind,train,order,tests)
        if not pre[kind]['ready']:
            break
    assert len({v['initial'] for v in pre.values()})==1
    if all(r['ready'] for r in pre.values()):
        for key in ORDERS:
            if not pre[key]['timely']:
                continue
            arms,logs={},{}
            for kind in BRANCHES:
                state=states['joint' if kind=='joint' else key]
                control=logs['frozen']['routed'] if logs else None
                arms[kind],logs[kind]=arm(a,key,kind,data,tests,state,control)
                if kind in ('random','winner'):
                    assert arms[kind]['before']==arms['frozen']['before']
                    assert logs[kind]['routed'][0]==control[0]
                if kind in ('joint','blocked'):
                    assert arms[kind]['before']==pre['joint' if kind=='joint' else key]['milestones']['4096']
            assert abs(logs['blocked']['routed'][0]-logs['frozen']['live'][0])<1e-12
            report['arms'][key]=arms
            report['decisions'][key]=decisions(arms)
            print(key,report['decisions'][key],flush=True)
    verdicts=report['decisions']
    report['passed']=dict(primary=len(verdicts)==2 and all(v['primary']['passed'] for v in verdicts.values()))
    for k in ('blocked','joint'):
        report['passed'][k]=len(verdicts)==2 and all(v['singles'][k]['passed'] for v in verdicts.values())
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
        from retrain_page import render
        render(args.out)
    else:
        experiment(args)
