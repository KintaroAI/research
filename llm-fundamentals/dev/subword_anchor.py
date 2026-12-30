"""F424. Test whether isolating the most recent ID helps compressed messages."""
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

import subword_listener as prior
import listener_adapter as bridge
import listener_score as metrics
import anchor_protocol as task
from subword_common import HERE, bind, digest, load, fingerprint, write, observations
from subword_countwords import store
from subword_listener import gpu

SPEC = HERE.parent/'tasks/00412-subword-anchor.json'
MODULES = prior.MODULES + ['subword_anchor','anchor_protocol','audit418','audit424','test_subword_anchor']


def sources(root):
    old, lm, paths, train, arc = prior.read_sources(root)
    cfg = bind(root/'exp_00257/001_corpus', SPEC, MODULES)
    p = root/'exp_00418/001_bridge'
    s = load(p/'verified.json')
    assert s == load(p/'scores.json') and s['setup'] == digest(p/'setup.json')
    c = load(p/'setup.json')
    for k, v in old.items():
        assert c[k] == v
    for k, h in s['raw'].items():
        assert digest(p/(k+'.npz')) == h
    for k, meta in s['training'].items():
        assert digest(p/(k+'.pt')) == meta['weights']
    with np.load(p/'inputs.npz') as z:
        for key, a in arc.items():
            np.testing.assert_array_equal(a, z[key], strict=True)
    trees = {k:bridge.writer(paths[k],'cuda') for k in ('Copy','Split')}
    for k,m in trees.items():
        assert bridge.state(m) == c['report'][k]['state']
    cfg.update(initial=c['initial'], frozen=c['frozen'], eligible=c['eligible'],
               f418=digest(p/'verified.json'), report={}, scale={}, calibration={})
    x = gpu(train.astype('i8'))
    y = gpu(arc['report'].astype('i8'))
    for k in task.ARMS:
        ratio, value = task.scale(k,lm,trees,x[:4096,:16])
        cfg['scale'][k] = ratio.cpu().tolist()
        cfg['calibration'][k] = value
    for k in ('Copy','Split'):
        _, cfg['report'][k] = prior.source_bank(k,trees[k],lm,task.overlap(y[:,:16]))
    return cfg, lm, trees, x, y, arc, p


@torch.no_grad()
def evaluate(name, adapter, lm, table, y, arc):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        z = torch.cat([task.read(name, adapter, lm, v, ids[:,15])
                       for v,ids in zip(table.split(256), y.split(256), strict=True)])
    if name in task.DIRECT:
        assert torch.equal(z[:,1],lm.table(y[:,15]))
    payload, costs = {}, {}
    for label in metrics.CONDITIONS:
        prefix = z if label == 'direct' else z[gpu(arc[label])]
        result = bridge.score(lm,prefix,y[:,16:])
        costs[label] = metrics.bits(result)
        payload.update({label+'_'+k:v for k,v in result.items()})
    return payload,costs


def stored(p, k):
    with np.load(p/(k+'.npz')) as z:
        return {a:metrics.bits({'total':z[a+'_total'],'chosen':z[a+'_chosen']})
                for a in metrics.CONDITIONS}


def immutable(cfg,lm,trees):
    assert bridge.state(lm)==cfg['frozen']
    for k,m in trees.items():
        assert bridge.state(m)==cfg['report'][k]['state']
    for m in (lm,*trees.values()):
        assert not any(w.requires_grad or w.grad is not None for w in m.parameters())


def qualify(cfg,lm,trees,x,y,arc,p):
    pool = bridge.fresh(lm)
    pool.load_state_dict(torch.load(p/'Pool.pt',map_location='cpu',weights_only=True))
    ones = torch.ones(2,device='cuda')
    table = task.encode('Pool',lm,trees,y[:,:16],ones)
    payload, _ = evaluate('Pool',pool,lm,table,y,arc)
    assert store(p,'Pool',payload,True)[0] == load(p/'verified.json')['raw']['Pool']
    sample = x[:256]
    source = sample[:,:16]
    altered = source.clone()
    assert torch.equal(task.overlap(source),torch.cat([source[:,:8],source[:,7:15]],1))
    assert np.array_equal(np.sort(task.PERM),np.arange(256))
    ref = task.rms(task.raw('Pool',lm,trees,x[:4096,:16]))
    for k in task.ARMS:
        ratio = gpu(cfg['scale'][k])
        a = task.raw(k,lm,trees,source)
        if k == 'Permute':
            expect = task.raw('Pool',lm,trees,source)
            assert torch.equal(a.index_select(2,gpu(np.argsort(task.PERM))),expect)
        torch.testing.assert_close(task.rms(task.raw(k,lm,trees,x[:4096,:16])*ratio[None,:,None]),
                                   ref,atol=1.e-8,rtol=1.e-6)
        for pos, fixed in ((0 if k=='First' else 15,0),(5,1)):
            altered.copy_(source)
            altered[:,pos] = (altered[:,pos]+531)%10000
            change = task.raw(k,lm,trees,altered)
            assert torch.equal(a[:,fixed],change[:,fixed])
            assert (a[:,1-fixed]!=change[:,1-fixed]).any(1).all()
        bank = task.encode(k,lm,trees,source,ratio)
        adapter = bridge.fresh(lm)
        with torch.no_grad(), sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda',dtype=torch.bfloat16):
            v = task.read(k,adapter,lm,bank,source[:,15])
            if k in task.DIRECT:
                assert torch.equal(v[:,1],lm.table(source[:,15]))
            before = bridge.predict(lm,v,sample[:,16:])
            after = bridge.predict(lm,v,(sample[:,16:]+17)%10000)
            assert torch.equal(before[:,0],after[:,0])
            assert (before[:,1]!=after[:,1]).any(-1).all()
        idx = gpu(np.arange(len(sample)))
        step = task.updater(k,adapter,lm,bank,sample,idx)
        assert bridge.state(adapter) == cfg['initial']
        value = step(idx,gpu(.0001)).clone()
        assert torch.isfinite(value).all() and value[1]>0
        assert bridge.state(adapter) != cfg['initial']
        assert all(g.norm()>0 for g in adapter.net[-1].weight.grad.chunk(2))
        immutable(cfg,lm,trees)
        print('Qualified',k,cfg['scale'][k])
        del step, adapter
    checks = {k:dict(mean=.02,ci95=[.01,.03]) for k in
              ('Pool','Last','Split','strict','ending','neither')}
    assert task.gate(checks)=='success'
    checks['Pool']['ci95']=[-.02,.02]
    assert task.gate(checks)=='inconclusive'
    checks['Pool']['mean']=-.021
    assert task.gate(checks)=='negative'
    counts = dict(**cfg['eligible'], replay=3, decode=2, fits=10,
                  positions=10, direct=2, scales=4096, rules=3)
    cfg['observations'] = observations(SPEC,{k:(0,v) for k,v in counts.items()})


def fit(out, name, cfg, lm, table, data, order, rates, verify):
    path, log = out/(name+'.pt'), out/(name+'.npy')
    model = bridge.fresh(lm)
    assert bridge.state(model) == cfg['initial']
    encoded = fingerprint(table.cpu().numpy())
    if verify:
        row = load(out/'scores.json')['training'][name]
        assert digest(path) == row['weights'] and digest(log) == row['log']
        assert row['messages'] == encoded
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        assert row['final'] == bridge.state(model)
        return model, row
    assert not path.exists() and not log.exists()
    step = task.updater(name, model, lm, table, data, order[0])
    assert bridge.state(model) == cfg['initial']
    torch.cuda.synchronize()
    start = time.monotonic()
    trace = torch.empty((len(order), 2), device='cuda')
    for i in range(len(order)):
        trace[i].copy_(step(order[i], rates[i]))
        if (i+1) % 512 == 0:
            window = trace[i-511:i+1]
            assert torch.isfinite(window).all()
            print(name, i+1, 'train nats', round(window[:, 0].mean().item(),5),
                  'seconds', round(time.monotonic()-start,1))
    data = trace.cpu().numpy()
    row = dict(seconds=time.monotonic()-start, steps=len(trace), messages=encoded,
               final=bridge.state(model), epochs=data.astype('f8').reshape(4,-1,2).mean(1).tolist())
    assert row['final'] != cfg['initial']
    torch.save(model.state_dict(), path)
    np.save(log, data)
    row.update(weights=digest(path), log=digest(log))
    return model, row


def main(mode,out,root):
    out.mkdir(exist_ok=True,parents=True)
    cfg,lm,trees,x,y,arc,p = sources(root)
    setup = out/'setup.json'
    if mode=='preflight':
        qualify(cfg,lm,trees,x,y,arc,p)
        print('Readback', {k:v['exact'] for k,v in cfg['report'].items()})
        return write(setup,cfg)
    admitted = load(setup)
    assert admitted.pop('observations') and admitted==cfg
    verify = mode=='verify'
    assert verify or not (out/'scores.json').exists()
    order,rates = gpu(arc['steps']),gpu(arc['rates'])
    training,raw,wires = {},{},{}
    scores = {k:stored(p,k) for k in ('Pool','Last','Split','Full')}
    for name in task.ARMS:
        ratio = gpu(cfg['scale'][name])
        bank = task.encode(name,lm,trees,x[:,:16],ratio)
        reader,training[name] = fit(out,name,cfg,lm,bank,x,order,rates,verify)
        del bank
        table = task.encode(name,lm,trees,y[:,:16],ratio)
        wires[name] = fingerprint(table.cpu().numpy())
        payload,scores[name] = evaluate(name,reader,lm,table,y,arc)
        raw[name] = store(out,name,payload,verify)[0]
        immutable(cfg,lm,trees)
        print(name, 'immediate bits', scores[name]['direct'][:,:8].mean())
        del table,reader
    assert wires['Tree']==wires['TreeDirect']
    assert wires['PoolDirect']==load(p/'setup.json')['report']['Pool']['wire']
    s = dict(training=training,raw=raw,wires=wires,setup=digest(setup),**task.summary(scores,arc))
    if verify:
        assert s==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),s)
    print('Primary and direct',s['decision'],s['direct'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
