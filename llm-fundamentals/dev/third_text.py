"""F00068. Continue a pair on a third source, without another slot."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import local_split as pilot
from local_split import te, cold, slow, ROWS, POINTS
from cold_start import ex, st

MODES = ('frozen', 'random', 'winner')


def data(seed):
    # F00040's corpus() also checks new S/G passages against train and probe H.
    _, tests, metadata = ex.corpus()
    train, probe, base = ex.mt.corpora()
    assert base == metadata['base']
    starts = te.starts(len(train['H']), ROWS//te.BATCH, seed+2).flatten()
    assert torch.equal(starts.sort().values, torch.arange(0, len(train['H'])-1, te.T))
    stream = torch.tensor(list(train['H']))[starts[:,None]+torch.arange(te.T+1)]
    read = np.frombuffer(probe['H'],np.uint8)
    tests['H'] = np.lib.stride_tricks.sliding_window_view(read,te.T+1)[::te.T].copy()
    assert len(tests['H']) == 512
    tape = balanced(ROWS,seed+3)
    return stream.cuda(), {k:torch.tensor(v,device='cuda',dtype=torch.long) for k,v in tests.items()}, tape, dict(
        base=metadata, order=te.digest(starts.numpy().tobytes()), random=te.digest(tape.tobytes()))


def balanced(n,seed):
    assert n>0 and n%2==0
    return np.random.default_rng(seed).permutation(np.repeat([0,1],n//2))


def clocks(opts,steps):
    for opt,n in zip(opts,steps,strict=True):
        assert n>=64 and opt.state and all(int(v['step'])==n for v in opt.state.values())
        cold.rate(opt,n)


def restore(path,ref,seed):
    state=torch.load(path,map_location='cpu',weights_only=True)
    nets,opts,steps=[],[],[]
    for entry in state:
        net=te.Model(200,0,seed).cuda()
        net.load_state_dict(entry['model'])
        opt=slow.slow_optimizer(net)
        opt.load_state_dict(entry['opt'])
        nets.append(net)
        opts.append(opt)
        steps.append(entry['step'])
    assert len(nets)==2 and [te.model_hash(m) for m in nets]==ref['hashes'][str(cold.END)]
    assert steps==ref['steps'][str(cold.END)] and sum(steps)==ROWS+cold.END
    clocks(opts,steps)
    return nets,opts,steps


def costs(before,after):
    new_gain=before['H']['routed']-after['H']['routed']
    damage={k:after[k]['routed']-before[k]['routed'] for k in before if k!='H'}
    peak=max(damage.values())
    return dict(gain=new_gain,damage=damage,peak=peak,pass_scores=peak<=.03 and new_gain>=.03,
                stop=peak>.15 or new_gain<-.15)


def inspect(trace,mode,tape):
    n=len(trace['best'])
    for name,values in trace.items():
        assert np.isfinite(values).all() and len(values)==n,name
    expected={'frozen':np.full(n,-1),'random':tape[:n],'winner':trace['best']}[mode]
    np.testing.assert_array_equal(trace['choice'],expected)


def run(a,key,mode,ref,seed,stream,tests,tape,before=None):
    nets,opts,steps=restore(a.base/(key+'-winner.pt'),ref,seed)
    initial=st.readout(nets,tests)
    assert {k:v for k,v in initial.items() if k!='H'}==ref['probes'][str(cold.END)]
    if before is not None:
        assert initial==before
    g=int(initial['old-G']['saved']<initial['old-G']['live'])
    traces,choices=[],[]
    checkpoints={}
    for i,row in enumerate(stream,1):
        if mode=='frozen':
            raw=torch.stack([st.sv.predict(net,row[None]) for net in nets],dim=1)
            which=-1
        else:
            selected=int(tape[i-1]) if mode=='random' else None
            raw,which=st.fit(nets,opts,steps,row[None],selected)
            cold.rate(opts[which],steps[which])
        traces.append(raw)
        choices.append(which)
        if i in POINTS:
            clocks(opts,steps)
            assert sum(steps)==ROWS+cold.END+(0 if mode=='frozen' else i)
            measures=st.readout(nets,tests)
            if mode=='frozen':
                assert measures==initial
            result=costs(initial,measures)
            checkpoints[str(i)]=dict(probes=measures,steps=list(steps),result=result,
                                      hashes=[te.model_hash(net) for net in nets])
            print(key,mode,i,steps,result,flush=True)
            if result['stop'] and i!=ROWS:
                break
    trace=st.make_trace(torch.stack(traces),choices)
    inspect(trace,mode,tape)
    actual=np.array([np.count_nonzero(trace['choice']==k) for k in (0,1)])
    np.testing.assert_array_equal(actual,np.array(steps)-np.array(ref['steps'][str(cold.END)]))
    state=[dict(model=m.state_dict(),opt=o.state_dict(),step=n) for m,o,n in zip(nets,opts,steps)]
    slow.write_check(a.out,key+'-'+mode,state,trace,a.action=='verify')
    if mode=='frozen':
        assert checkpoints[str(i)]['hashes']==ref['hashes'][str(cold.END)]
    return dict(end=i,initial=initial,at=checkpoints,g=g,updates=actual.tolist(),
                g_share=float(actual[g]/i) if mode!='frozen' else None,
                both=float(trace['routed'].mean()),passed=i==ROWS and result['pass_scores']),trace


def experiment(a):
    te.configure()
    ref=(a.base/'summary.json').read_bytes()
    initial=json.loads(ref)
    assert initial['passed'] and initial['script']==te.digest(Path(pilot.__file__).read_bytes())
    seed=initial['seed']
    stream,tests,tape,meta=data(seed)
    assert meta['base']=={k:v for k,v in initial['data'].items() if k!='schedule'}
    if a.action=='run':
        a.out.mkdir(parents=True,exist_ok=True)
        if any(a.out.iterdir()):
            raise FileExistsError('Choose an empty folder')
    summary=dict(source=te.digest(ref),script=te.digest(Path(__file__).read_bytes()),
                 torch=str(torch.__version__),device=torch.cuda.get_device_name(),data=meta,seed=seed,arms={})
    for key in ('SG','GS'):
        arms={}
        base=initial['arms'][key]['winner']
        for mode in MODES:
            before=arms['frozen']['initial'] if arms else None
            arm,trace=run(a,key,mode,base,seed,stream,tests,tape,before)
            if mode=='frozen':
                fixed=trace
            for col in ('live','saved','routed'):
                assert trace[col][0]==fixed[col][0]
            arm['online_gain']=float(fixed['routed'][:arm['end']].mean()-arm['both'])
            arms[mode]=arm
        summary['arms'][key]=arms
    summary['passed']=all(v['winner']['passed'] for v in summary['arms'].values())
    if a.action=='run':
        te.save_json(a.out,summary)
    else:
        assert summary==json.loads((a.out/'summary.json').read_text())


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['run','verify','page'])
    for flag in ('out','base'):
        cli.add_argument('--'+flag,type=Path,required=True)
    a=cli.parse_args()
    if a.action=='page':
        from third_text_page import render
        render(a.out)
    else:
        experiment(a)
