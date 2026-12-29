"""F196. Compare two-entry operators with the original F159 full-update graph."""
import gc
from pathlib import Path
import statistics
import sys
from unittest.mock import patch
import numpy as np
import torch

import branch_tree
from crossed_graph import Step, digest, flat, write
import normalized_cost as cost
import search_routes
from story_normalized import Reader
import test_branch_tree

SPEC = cost.HERE.parent/'tasks/00184-branch-cost.json'
ARMS = ('Dense','Tree','Tree2','TreeRandom','Key')
SHAPES = ((2,8192),(8,2048),(1,32768))
STARTS = (1461,1462)


def model(arm,seed):
    """Install the attention operation explicitly. State dict keys are shared."""
    assert arm in ARMS
    torch.manual_seed(seed)
    base = 'Dense' if arm=='Dense' else 'Tree'
    m = Reader(base).cuda()
    if arm in branch_tree.ARMS:
        branch_tree.install(m,arm)
    cost.wiring(m,base)
    return m


def prepare(arm,shape,r,pilot):
    m = model(arm,STARTS[r])
    x,rates = (a.cuda() for a in cost.inputs(shape,r,pilot))
    info = dict(arm=arm,shape=list(shape),round=r,seed=STARTS[r],byte_seed=1591+r,
                batches=cost.signature(x),rates=cost.signature(rates),initial=cost.signature(flat(m)),
                parameters=sum(p.numel() for p in m.parameters()))
    return m,x,rates,info


def jobs():
    for r,order in enumerate((ARMS, ARMS[::-1])):
        for shape in (SHAPES if r==0 else SHAPES[::-1]):
            for arm in order:
                yield r,shape,arm


def provenance(cache,archive):
    assert cost.read(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    f = cost.f156.qualified(157,archive)
    assert f['shape']==[2,8192] and f['torch']==torch.__version__
    assert digest(cache/'validation.bin')==search_routes.STREAM['validation']
    dev = cost.device(torch.cuda.get_device_name())
    assert '4090' in dev['name']
    return dict(spec_sha256=digest(SPEC),source=digest(archive/'setup.json'),rate=f['rate_sha'],
                validation=search_routes.STREAM['validation'],torch=str(torch.__version__),
                device=dev,initial=f['fits']['Tree']['initial'],
                code=search_routes.sources('branch_tree','branch_cost','test_branch_tree',
                          'normalized_cost','crossed','crossed_graph','story_normalized',
                          'normalized_stories','story_depth','story_rate','search_routes'))


def movement(arm,x,rates,m):
    """Compare the first update before discontinuous choices can diverge."""
    other = model(arm,STARTS[0])
    start = flat(m)
    g = Step(m,x[0])
    e = Step(other,x[0],graph=False)
    cost.check_reset(g)
    assert torch.equal(start,flat(m)) and torch.equal(start,flat(other))
    steps = []
    for i,(batch,rate) in enumerate(zip(x,rates,strict=True)):
        if i==3:
            assert float(rate)==0.
            saved = flat(m),flat(other)
        a,b = g(batch,rate).tolist(),e(batch,rate).tolist()
        if i==3:
            assert torch.equal(saved[0],flat(m)) and torch.equal(saved[1],flat(other))
        if i==4:
            assert rate>0 and not torch.equal(saved[0],flat(m)) and not torch.equal(saved[1],flat(other))
        assert torch.equal(g.batch,batch.long()) and torch.equal(g.lr,rate)
        assert cost.counters(g,i+1) and cost.counters(e,i+1)
        if i:
            assert not torch.equal(x[0],batch) and not torch.equal(rate,rates[0])
        gap,ref = float((flat(m)-flat(other)).norm()),float((flat(other)-start).norm())
        assert ref>0 and float((flat(m)-start).norm())>0 and np.isfinite(a+b+[gap,ref]).all()
        steps.append(dict(lr=float(rate),captured=a,eager=b,relative=gap/ref,loss=abs(a[0]-b[0])))
    return steps


@torch.no_grad()
def approximation(cache,archive):
    """Inspect projections on two complete held rows at one fixed weight state."""
    tokens = search_routes.inputs(cache,archive)[:16384].reshape(2,8192)
    reader = search_routes.frozen(archive,1461)
    values = []
    hooks = [layer.qkv.register_forward_hook(lambda mod,args,out: values.append(out))
             for layer in reader.layers]
    try:
        with torch.autocast('cuda',torch.bfloat16):
            reader(torch.as_tensor(tokens,device='cuda').long())
    finally:
        for hook in hooks:
            hook.remove()
    assert len(values)==4
    return [branch_tree.approximation(v) for v in values]


def controls(info,cache,archive):
    checks = test_branch_tree.checks(cuda=True)
    approx = approximation(cache,archive)
    cases = []
    for shape in SHAPES:
        for arm in ARMS:
            m,x,lr,meta = prepare(arm,shape,0,True)
            assert meta['initial']==info['initial'] and meta['parameters']==3215872
            qk = cost.projections(m,x[0,:,:-1].long())
            assert not any(row['mismatch'] or row['values'] for row in qk['layers'])
            with torch.no_grad(),torch.autocast('cuda',torch.bfloat16):
                a = m(x[0,:,:-1].long())
                b = m(x[1,:,:-1].long())
                edit = float((a-b).abs().max())
            del a,b
            steps = movement(arm,x,lr,m)
            cases.append(dict(**meta,**qk,steps=steps,edit=edit))
            print(shape,arm,'relative after 1 and 8',steps[0]['relative'],steps[-1]['relative'],flush=True)
            del m,x
            gc.collect()
    for shape in SHAPES:
        assert len({(z['batches'],z['rates']) for z in cases if z['shape']==list(shape)})==1
    n = len(cases)
    values = [(0,n),(0,3),(0,n),(min(z['edit'] for z in cases),n),
              (max(max(z['suffix']) for z in cases),n),(max(z['steps'][0]['loss'] for z in cases),n),
              (max(z['steps'][0]['relative'] for z in cases),n)]
    spec = cost.read(SPEC)
    obs = [dict(group=g['group'],metric=g['metric'],count=count,value=float(value))
           for g,(value,count) in zip(spec['input']+spec['control']+spec['measurement'],values,strict=True)]
    print('setup',obs,flush=True)
    return dict(info,checks=checks,approximation=approx,cases=cases,observations=obs)


def summarize(rows):
    summary = {}
    for shape in SHAPES:
        by_seed = {}
        for r,seed in enumerate(STARTS):
            entries = [v for v in rows if v['round']==r and v['shape']==list(shape)]
            assert len(entries)==len(ARMS)==len(set(z['arm'] for z in entries))
            assert len({(z['initial'],z['batches'],z['rates']) for z in entries})==1
            assert all(z['seed']==seed and z['parameters']==3215872 for z in entries)
            ms = {v['arm']:statistics.median(v['sample_ns'])/1e6/cost.CHUNK for v in entries}
            by_seed[str(seed)] = {v['arm']:dict(ms=ms[v['arm']],speed=ms['Dense']/ms[v['arm']],
                                   peak_mib=v['peak_bytes']/2**20,startup_ms=v['startup_ns']/1e6)
                                  for v in entries}
        summary[str(shape[1])] = by_seed
    passed = all(z['Key']['speed']>=1.25 for z in summary['8192'].values())
    return dict(results=summary,decision='success' if passed else 'negative')


def verify(rows):
    """Check recorded windows, draw identities and arithmetic without rerunning a timer."""
    for f,(r,shape,arm) in zip(rows,jobs(),strict=True):
        assert (f['round'],f['shape'],f['arm'])==(r,list(shape),arm)
        x,lr=cost.inputs(shape,r,False)
        assert f['batches']==cost.signature(x) and f['rates']==cost.signature(lr)
        assert f['initial']==cost.signature(flat(model(arm,STARTS[r])))
        assert len(f['sample_ns'])==5 and min(f['sample_ns'])>0 and f['steps']==88
        assert np.shape(f['meter'])==(88,2) and np.isfinite(f['meter']).all()
    out = summarize(rows)
    for f in rows:
        single = out['results'][str(f['shape'][1])][str(f['seed'])][f['arm']]
        assert np.isclose(np.median(np.array(f['sample_ns'])/16e6),single['ms'])
    return out


def main(mode,out,cache,archive):
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    out.mkdir(parents=True,exist_ok=True)
    gate = out/'setup.json'
    info = provenance(cache,archive)
    if mode=='preflight':
        write(gate,controls(info,cache,archive))
        return
    setup = cost.read(gate)
    assert all(setup[k]==v for k,v in info.items())
    path = out/'timing.json'
    if mode=='run':
        rows = []
        with patch.object(cost,'prepare',prepare):
            for r,shape,arm in jobs():
                row = cost.timed(r,shape,arm)
                rows.append(row)
                write(path,dict(setup=digest(gate),rows=rows))
                print(STARTS[r],shape,arm,statistics.median(row['sample_ns'])/16e6,flush=True)
        write(out/'scores.json',dict(timing=digest(path),**summarize(rows)))
        return
    assert mode=='verify'
    raw = cost.read(path)
    assert raw['setup']==digest(gate)
    obj = dict(timing=digest(path),**verify(raw['rows']))
    assert obj==cost.read(out/'scores.json')
    write(out/'verified.json',obj)
    print(obj['results']['8192'],obj['decision'])


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
