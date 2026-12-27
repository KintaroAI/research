"""Check whether forcing pre-switch choices helps across the full Shakespeare probe."""
import argparse
import json
import torch
from pathlib import Path
import tiny_experts as te


def restore(out, arm, seed, stage):
    net=te.Model(arm['bank'],arm['group'],seed).cuda()
    saved=torch.load(out/(arm['name']+'-'+stage+'.pt'),map_location='cuda',weights_only=True)
    net.load_state_dict(saved['model'])
    return net


@torch.no_grad()
def measure(out):
    te.configure()
    report=json.loads((out/'summary.json').read_text())
    _,probes,meta=te.read_data('cuda')
    assert report['data']==meta
    p=probes['A']
    results={}
    for arm in report['arms']:
        if not (arm['group'] and arm['forced']):
            continue
        if arm['forced']['now_bpb']-arm['forced']['old_routes_bpb']<.1:
            continue
        old=restore(out,arm,report['seed'],'A')
        new=restore(out,arm,report['seed'],'B')
        ref,_,routes,_=te.evaluate(old,p,capture=True)
        assert te.evaluate(old,p,forced=routes)[0]==ref
        saved_routes=torch.load(out/(arm['name']+'-routes.pt'),map_location='cuda',weights_only=True)
        assert torch.equal(routes[:64],saved_routes)
        forced=te.compare_routes(new,p,routes)
        assert arm['records'][-1]['A']['bpb']==forced['now_bpb']
        results[arm['name']]=dict(before=ref['bpb'],**forced)
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--check',action='store_true')
    a=parser.parse_args()
    path=a.out/'full_routes.json'
    result=measure(a.out)
    if a.check:
        assert json.loads(path.read_text())==result
    else:
        path.write_text(json.dumps(result,indent=2)+'\n')
    print(result)
