"""F00043. Single slow learners with blocked and alternating pretraining."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

import small_steps as ss
from small_steps import st, sv, ex, slow, te


def load(folder,kind,key,ref):
    if kind=='joint':
        file,record=folder/'SG-4096.pt',ref['records']['SG'][-1]
    else:
        file,record=folder/f'{key}-2048.pt',ref['arms'][key]['records'][-1]
    state=torch.load(file,map_location='cuda',weights_only=True)
    assert state['step']==4096
    model=te.Model(200,0).cuda()
    model.load_state_dict(state['model'])
    assert te.model_hash(model)==record['model']
    opt=slow.slow_optimizer(model)
    opt.load_state_dict(state['optimizer'])
    assert all(int(v['step'])==4096 for v in opt.state.values())
    return model,opt,record


def probe(net,tests):
    result={}
    for k,rows in tests.items():
        losses=torch.cat([sv.predict(net,x) for x in rows.split(32)])
        result[k]=dict(routed=float(losses.double().mean())/math.log(2))
    return result


def run(a,kind,key,ref,data,tests,control):
    net,opt,reference=load(a.source if kind=='joint' else a.blocks,kind,key,ref)
    before=probe(net,tests)
    assert all(abs(before['old-'+k]['routed']-reference['bpb'][k])<1e-6 for k in key)
    sources=ex.visits(key)
    pos={k:0 for k in key}
    steps=[4096]
    trace=[]
    for i,k in enumerate(sources):
        row=data[k][pos[k]:pos[k]+1]
        pos[k]+=1
        raw,branch=st.fit([net],[opt],steps,row,0)
        assert branch==0 and abs(opt.param_groups[0]['lr']-.0001)<1e-12
        trace.append(raw[:,0].double().mean()/math.log(2))
        if i==511:
            first=torch.stack(trace).cpu().numpy()
            assert np.isfinite(first).all()
            if st.fail_fast(first,control,st.labels(key,sources[:512])):
                break
    costs=torch.stack(trace).cpu().numpy()
    assert np.isfinite(costs).all()
    assert steps[0]==4096+len(costs) and all(int(v['step'])==steps[0] for v in opt.state.values())
    if kind=='blocked':
        with np.load(a.pair/f'{key}-winner.npz') as old:
            assert abs(float(old['live'][0])-costs[0])<1e-12
    state=dict(model=net.state_dict(),opt=opt.state_dict(),step=steps[0])
    slow.write_check(a.out,f'{key}-{kind}',state,dict(routed=costs),a.action=='verify')
    dummy=np.full(len(costs),-1)
    score=st.summarize(dict(routed=costs,choice=dummy,best=dummy),key,sources)
    print(key,kind,score,flush=True)
    return dict(scores=score,before=before,after=probe(net,tests),model=te.model_hash(net))


def paired(control,proposed):
    if control['scores']['updates']<2048:
        return dict(passed=False,stopped=True)
    gain=control['scores']['total']-proposed['scores']['total']
    stream={k:proposed['scores'][k]-control['scores'][k] for k in 'SG'}
    probe={k:v['routed']-control['after'][k]['routed'] for k,v in proposed['after'].items()}
    return dict(stopped=False,passed=gain>=.03 and max(stream.values())<=.03 and
                max(probe.values())<=.03,gain=gain,stream_cost=stream,probe_cost=probe)


def read_pair(folder,report,key):
    for kind in ('winner','frozen'):
        with np.load(folder/f'{key}-{kind}.npz') as prior:
            check=st.summarize(prior,key,ex.visits(key))
            assert check==report['arms'][key][kind]['scores']
            if kind=='winner':
                tied=prior['routed']
            else:
                control=prior['routed']
    return tied,control


def experiment(a):
    te.configure()
    data,tests,meta=ex.corpus()
    data,tests=({k:torch.tensor(v,dtype=torch.long,device='cuda') for k,v in group.items()}
                for group in (data,tests))
    src,blocks,pair=(json.loads((p/'summary.json').read_text()) for p in (a.source,a.blocks,a.pair))
    assert meta==pair['data'] and meta['base']==src['data']
    assert src['order']==blocks['order'] and pair['script']==te.digest(Path(ss.__file__).read_bytes())
    if a.action=='run':
        if a.out.exists() and any(a.out.iterdir()):
            raise FileExistsError('Use an empty output folder')
        a.out.mkdir(parents=True,exist_ok=True)
    report=dict(arms={},decisions={},data=meta,script=te.digest(Path(__file__).read_bytes()),
                device=torch.cuda.get_device_name(),torch=str(torch.__version__))
    for key in ('SG','GS'):
        scores,control=read_pair(a.pair,pair,key)
        path=a.out/f'{key}-winner.npz'
        if a.action=='run':
            np.savez(path,routed=scores)
        else:
            with np.load(path) as stored:
                np.testing.assert_array_equal(scores,stored['routed'])
        proposed=pair['arms'][key]['winner']
        arms={kind:run(a,kind,key,ref,data,tests,control)
              for kind,ref in [('blocked',blocks),('joint',src)]}
        verdict={kind:paired(row,proposed) for kind,row in arms.items()}
        report['decisions'][key]=verdict
        report['arms'][key]=dict(**arms,winner=proposed)
        print(key,verdict,flush=True)
    if a.action=='run':
        te.save_json(a.out,report)
    else:
        assert report==json.loads((a.out/'summary.json').read_text())


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['run','verify','page'])
    for key in ('blocks','source','pair','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    args=cli.parse_args()
    if args.action=='page':
        from one_page import render
        render(args.out)
    else:
        experiment(args)
