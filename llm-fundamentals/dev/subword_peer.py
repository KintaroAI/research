"""F428. Hold the objective, stream, listener and literal fixed when crossing tables."""
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

import anchor_protocol as anchor
import listener_adapter as bridge
import peer_protocol as peer
import subword_anchor as prior
import subword_dense as dense
import subword_listener as listener
from subword_common import HERE, Step, bind, digest, fingerprint, load, observations, stream, write
from subword_countwords import store
from subword_listener import gpu
from subword_model import Reader, WORDS

SPEC = HERE.parent/'tasks/00416-subword-peer.json'
MODULES = prior.MODULES + ['peer_protocol','subword_peer','audit428','test_subword_peer']


def seeded(seed):
    torch.manual_seed(seed)
    return Reader().cuda()


def sources(root):
    before, a, writers, x, y, arc, q = prior.sources(root)
    p = {257:root/'exp_00257/001_corpus', 258:root/'exp_00258/001_dense',
         418:q, 424:root/'exp_00424/001_anchor'}
    cfg = bind(p[257],SPEC,MODULES)
    s = load(p[424]/'verified.json')
    assert s==load(p[424]/'scores.json') and s['setup']==digest(p[424]/'setup.json')
    c = load(p[424]/'setup.json')
    assert c.pop('observations') and before==c
    for k, h in s['raw'].items():
        assert digest(p[424]/(k+'.npz'))==h
    for k, rec in s['training'].items():
        assert digest(p[424]/(k+'.pt'))==rec['weights']
    a_record = load(p[258]/'verified.json')
    assert a_record['training']['log']==digest(p[258]/'updates.npz')
    assert a_record['raw']==digest(p[258]/'predictions.npz')
    order,rates = dense.schedule(len(stream(p[257],'train')))
    assert order.shape==(48421,8)
    with np.load(p[258]/'updates.npz') as z:
        np.testing.assert_array_equal(z['order'],order)
        np.testing.assert_array_equal(z['rates'],rates)
    starts = {}
    for seed in (dense.SEED,peer.SEED):
        m = seeded(seed)
        starts[str(seed)] = bridge.state(m)
        if seed==dense.SEED:
            assert torch.equal(a.table.weight[WORDS:],m.table.weight[WORDS:])
    assert len(set(starts.values()))==2
    cfg.update(f424=digest(p[424]/'verified.json'), f418=before['f418'],
               f258=digest(p[258]/'verified.json'),eligible=before['eligible'],
               initial=before['initial'],A=before['frozen'],trees=before['report'],
               starts=starts,schedule=fingerprint(order),rates=fingerprint(rates))
    return cfg,p,{'A':a},writers,x,y,arc


def load_adapter(lm, path):
    net=bridge.fresh(lm)
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return net.eval().requires_grad_(False)


def setup_check(cfg,p,readers,writers,x,y,arc):
    a=readers['A']
    aa=load_adapter(a,p[418]/'Pool.pt')
    bank=peer.pack('AA',readers,writers,y[:,:16],torch.ones(2,device='cuda'))
    raw,_=prior.evaluate('AA',aa,a,bank,y,arc)
    store(p[418],'Pool',raw,True)
    assert dense.analytic() < 1.e-10
    m=seeded(peer.SEED)
    val=dense.sample(p[257],'validation',8)
    with torch.no_grad():
        z=m.hidden(m.table(val[:2,:16]))
        assert torch.equal(m.read(z), z@m.table.weight[:WORDS].T)
        first=bridge.predict(m,m.table(x[:256,:16]),x[:256,16:])
        changed=bridge.predict(m,m.table(x[:256,:16]),(x[:256,16:]+141)%WORDS)
        assert torch.equal(first[:,0],changed[:,0])
        assert (first[:,1]!=changed[:,1]).any(-1).all()
    step=Step(m,val,dense.objective)
    assert bridge.state(m)==cfg['starts'][str(peer.SEED)]
    v=step(val,gpu(.00005)).clone()
    assert torch.isfinite(v).all() and v[1]>0
    assert bridge.state(m)!=cfg['starts'][str(peer.SEED)]
    assert bridge.state(a)==cfg['A']
    assert all(q.grad is not None and q.grad.abs().sum()>0 for q in m.parameters())
    checks={'own':dict(mean=0.,ci95=[-.01,.02]),'W':dict(mean=.03,ci95=[.01,.1]),
            'ending':dict(mean=.03,ci95=[.01,.1]),'neither':dict(mean=.01,ci95=[.005,.02])}
    case={'BA':checks,'AB':checks}
    assert peer.verdict(case,case)=='success'
    checks['own']['ci95'][0]=-.02
    assert peer.verdict(case,case)=='inconclusive'
    checks['own']['mean']=-.021
    assert peer.verdict(case,case)=='negative'
    counts=dict(**cfg['eligible'],replay=3,start=2,update=1,schedule=48421,
                logits=8192,causal=256,decisions=3)
    cfg['observations']=observations(SPEC,{k:(0,v) for k,v in counts.items()})


def language(out,cfg,p,verify):
    if verify:
        rec=load(out/'reader.json')
        b=seeded(peer.SEED)
        reserved=b.table.weight[WORDS:].detach().clone()
        b.load_state_dict(torch.load(out/'terminal.pt',map_location='cpu',weights_only=True))
        assert torch.equal(reserved,b.table.weight[WORDS:])
    else:
        assert not (out/'terminal.pt').exists()
        torch.manual_seed(peer.SEED)
        b,rec=dense.train(out,p[257])
        write(out/'reader.json',rec)
    assert rec['weights']==digest(out/'terminal.pt') and rec['log']==digest(out/'updates.npz')
    assert rec['setup']==digest(out/'setup.json') and rec['steps']==48421
    with np.load(out/'updates.npz') as z:
        assert fingerprint(z['order'])==cfg['schedule'] and fingerprint(z['rates'])==cfg['rates']
        assert z['log'].shape==(48421,2) and np.isfinite(z['log']).all()
    b.zero_grad(set_to_none=True)
    return b.eval().requires_grad_(False),rec


def immutable(cfg, readers, writers, stamp):
    assert bridge.state(readers['A'])==cfg['A'] and bridge.state(readers['B'])==stamp
    assert all(bridge.state(m)==cfg['trees'][k]['state'] for k,m in writers.items())
    assert all(v.grad is None and not v.requires_grad for m in [*readers.values(),*writers.values()]
               for v in m.parameters())


def calibrate(out,cfg,p,readers,writers,x,y,arc,verify,costs,save):
    b=readers['B']
    stamp=bridge.state(b)
    gate=dict(B=stamp, scale={}, general={}, pilot={}, difference={})
    rows=dense.sample(p[257],'report',256)
    for label,model in readers.items():
        cost,pred=dense.text_scores(model, rows)
        gate['general'][label]=float(cost.mean())
        if label=='A':
            with np.load(p[258]/'predictions.npz') as old:
                np.testing.assert_array_equal(old['predictions'],pred)
                np.testing.assert_allclose(old['cost'],cost,rtol=0,atol=1.e-5)
        else:
            if verify:
                alternate,choices=dense.text_scores(model,rows,replay=True)
                np.testing.assert_allclose(cost,alternate,rtol=0,atol=1.e-5)
                np.testing.assert_array_equal(choices,pred)
            save('text',dict(cost=cost,pred=pred))
    gate['difference']['text']=gate['general']['B']-gate['general']['A']
    gate['pilot']['B']=listener.qualify_reader(b,gpu(arc['pilot'].astype('i8')))
    for label,offset in [('Full',0),('Tail',14)]:
        source=b.table(y[:,offset:16])
        payload,costs[label+'B']=prior.evaluate(label,torch.nn.Identity(),b,source,y,arc)
        save(label+'B',payload)
        delta=costs[label+'B']['direct'][:,:8]-costs[label+'A']['direct'][:,:8]
        gate['difference'][label]=float(delta.mean())
    gate['passed']=max(abs(v) for v in gate['difference'].values())<.05
    print('Reader comparison',gate['difference'],'eligible',gate['passed'])
    if not gate['passed']:
        write(out/'blocked.json',gate)
        raise RuntimeError('New language model outside the registered tolerance')
    _,record=listener.source_bank('Split',writers['Split'],b,y[:,:16])
    assert record==load(p[418]/'setup.json')['report']['Split']
    assert gate['pilot']['B']>=.02 and record['exact']>=8111 and cfg['trees']['Split']['exact']>=8111
    sample=x[:256]
    for k in peer.FITS:
        lm=readers[k[-1]]
        rate=peer.factor(k,readers,writers,x[:4096,:16])
        gate['scale'][k]=rate.cpu().tolist()
        bank=peer.pack(k,readers,writers,sample[:,:16],rate)
        if k!='SplitB':
            assert torch.equal(bank[:,1],lm.table(sample[:,15]).half())
            changed=sample[:,:16].clone()
            changed[:,15]=(changed[:,15]+137)%WORDS
            altered=peer.pack(k,readers,writers,changed,rate)
            assert torch.equal(altered[:,0],bank[:,0])
            assert (altered[:,1]!=bank[:,1]).any(1).all()
        adapter=bridge.fresh(lm)
        with torch.no_grad(),sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
            v=adapter(bank)
            clean=bridge.predict(lm,v,sample[:,16:])
            changed=bridge.predict(lm,v,(sample[:,16:]+71)%WORDS)
            assert torch.equal(clean[:,0],changed[:,0])
            assert (clean[:,1]!=changed[:,1]).any(-1).all()
        ids=gpu(np.arange(len(sample)))
        step=bridge.updater(adapter,lm,bank,sample[:,16:],ids)
        assert bridge.state(adapter)==cfg['initial']
        loss=step(ids,gpu(.0001)).clone()
        assert torch.isfinite(loss).all() and loss[1]>0
        assert bridge.state(adapter)!=cfg['initial']
        assert all(z.norm()>0 for z in adapter.net[-1].weight.grad.chunk(2))
        immutable(cfg,readers,writers,stamp)
        del step,adapter
    if verify:
        assert gate==load(out/'qualification.json')
    else:
        write(out/'qualification.json',gate)
    print('All six adapter inputs qualified')
    return gate


def main(mode,out,root):
    out.mkdir(exist_ok=True,parents=True)
    cfg,p,readers,writers,x,y,arc=sources(root)
    setup=out/'setup.json'
    if mode=='preflight':
        setup_check(cfg,p,readers,writers,x,y,arc)
        print('Schedule, starts, F418 replay, F424 controls, update and prediction timing qualified')
        return write(setup,cfg)
    checked=load(setup)
    assert checked.pop('observations') and checked==cfg
    verify=mode=='verify'
    readers['B'],fit=language(out,cfg,p,verify)
    costs={k:prior.stored(p[i],label) for k,(i,label) in peer.ORIGINAL.items()}
    logs,raw,wires={},{},{}
    def save(k,data):
        raw[k]=store(out,k,data,verify)[0]
    gate=calibrate(out,cfg,p,readers,writers,x,y,arc,verify,costs,save)
    order,rates=gpu(arc['steps']),gpu(arc['rates'])
    for k in peer.FITS:
        lm=readers[k[-1]]
        factor=gpu(gate['scale'][k])
        table=peer.pack(k,readers,writers,x[:,:16],factor)
        adapter,logs[k]=listener.fit(out,k,cfg,lm,table,x[:,16:],order,rates,verify)
        del table
        query=peer.pack(k,readers,writers,y[:,:16],factor)
        wires[k]=fingerprint(query.cpu().numpy())
        data,costs[k]=prior.evaluate(k,adapter,lm,query,y,arc)
        save(k,data)
        immutable(cfg,readers,writers,gate['B'])
        print(k,'immediate bits',costs[k]['direct'][:,:8].mean())
        if k in ('AB','BA'):
            path=out/'BB.pt' if k=='AB' else p[418]/'Pool.pt'
            frozen=load_adapter(lm,path)
            swap='Swap'+k[-1]
            data,costs[swap]=prior.evaluate(swap,frozen,lm,query,y,arc)
            save(swap,data)
            print(swap,'immediate bits',costs[swap]['direct'][:,:8].mean())
        del query,adapter
    assert wires['SplitB']==load(p[418]/'setup.json')['report']['Split']['wire']
    assert logs['SplitB']['messages']==load(p[418]/'verified.json')['training']['Split']['messages']
    s=dict(setup=digest(setup),raw=raw,wires=wires,reader=fit,training=logs,
           gate=digest(out/'qualification.json'),**peer.assess(costs,arc))
    if verify:
        assert s==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),s)
    print('Cross and frozen outcomes',s['decision'],s['frozen'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
