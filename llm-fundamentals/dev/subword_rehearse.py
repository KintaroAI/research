"""F453. Count-matched practice for the independent F449 readers."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

import courier_model as net
import listener_adapter as bridge
import rehearse_fit as fit
import rehearse_score as score
import subword_chain as chain
from subword_common import HERE, bind, digest, fingerprint, load, observations, stream, write
from subword_countwords import store
from subword_listener import gpu

SPEC = HERE.parent/'tasks/00441-subword-rehearse.json'
MODULES = chain.MODULES+['subword_rehearse','rehearse_score','rehearse_fit',
                          'audit453','test_subword_rehearse']
eq = np.testing.assert_array_equal
windows = np.lib.stride_tricks.sliding_window_view


def eligible(train,starts,pieces,held,protected):
    bad = np.array([b'\n\n' in s for s in pieces])
    bad[held] = True
    blocked = bad[train]
    left = np.array([s.endswith(b'\n') for s in pieces])
    right = np.array([s.startswith(b'\n') for s in pieces])
    pairs = left[train[:-1]]&right[train[1:]]
    blocked[1:] |= pairs
    blocked[:-1] |= pairs
    clean = (starts>=212000000)&~windows(blocked,72)[starts].any(1)
    valid = starts[clean]
    assert len(valid)==1889278
    exclude = np.unique(np.ascontiguousarray(protected[:,:8]).view('V16').ravel())
    for i in range(4):
        z = train[valid[:,None]+16*i+np.arange(8)].view('V16').ravel()
        match = np.minimum(np.searchsorted(exclude,z),len(exclude)-1)
        valid = valid[exclude[match]!=z]
    assert len(valid)==1751626
    return valid


def sources(root,out,preflight):
    cfg0,p,models,senders,heads,panels,marks = chain.sources(root)
    corpus = root/'exp_00257/001_corpus'
    cfg = bind(corpus,SPEC,MODULES)
    q = root/'exp_00449/001_chain'
    s = load(q/'verified.json')
    original = load(q/'setup.json')
    assert s==load(q/'scores.json') and s['setup']==digest(q/'setup.json')
    assert s['decision']=='negative' and all(original[k]==v for k,v in cfg0.items())
    for k,v in s['raw'].items():
        assert digest(q/(k+'.npz'))==v
    train = stream(corpus,'train')
    with np.load(root/'exp_00348/001_gap/panel.npz') as z:
        pilot = z['windows'][z['arrival'].ravel()[:512],32:120]
    with np.load(p/'inputs.npz') as z:
        eq(pilot[:,48:],z['pilot'],strict=True)
        starts = z['listener']-48
        held = z['held']
    protected = np.vstack([x[:,:64].reshape(-1,16) for x in (*panels.values(),pilot)])
    pieces = [bytes.fromhex(h) for h in load(corpus/'pieces.json')]
    valid = eligible(train,starts,pieces,held,protected)
    use = np.random.default_rng(4531).permutation(valid)[:fit.STEPS*fit.BATCH]
    assert len(np.unique(use))==1048576 and len(held)==476
    ids = windows(train,72)[use]
    eq(ids[:,48:],windows(train,24)[use+48])
    packet = store(out,'inputs',dict(starts=use,pilot=pilot),not preflight)[0]
    cfg.update(f449=digest(q/'verified.json'),f440=cfg0['f440'],models=cfg0['models'],
               scales=cfg0['scales'],packet=packet,eligible=fingerprint(valid),
               stream=fingerprint(ids),senders=cfg0['senders'],receivers=cfg0['receivers'])
    return (cfg,p,q,models,heads,senders,panels,marks,
            gpu(ids.astype('i8')),gpu(pilot.astype('i8')))


def packets(method,models,senders,ids,cfg):
    for block in ids[:,:64].split(16,dim=1):
        yield net.pack(method,models,senders.get(method),block,cfg['scales'][method])


def host_bank(messages,n):
    bank = torch.empty(n,4,2,256,dtype=torch.half)
    for j,m in enumerate(messages):
        bank[:,j].copy_(m.cpu())
    assert j==3
    for chunk in bank.split(65536):
        assert torch.isfinite(chunk).all()
    return bank


@torch.no_grad()
def replay(models,senders,heads,panels,marks,cfg,p,q):
    expected = load(q/'setup.json')['qualified']
    lm = models['B']
    for name,data in panels.items():
        def check(label,rec):
            store(q,name+label,rec,True)
        rows = gpu(data.astype('i8'))
        prices,effects = chain.raw_tests(lm,rows,marks[name],check)
        assert effects==expected[name]['effects']
        print(name,'raw control',effects)
        for w in score.WRITERS:
            wires = list(packets(w,models,senders,rows,cfg))
            stats = chain.reader(name,w,rows,wires,lm,heads[w],p,False,prices,check)
            assert stats==expected[name]['ordered'][w]
        print(name,'all original layouts reproduced')


@torch.no_grad()
def evaluate(rows,lm,wires,layers,save):
    for k,adapter in layers.items():
        head = SimpleNamespace(predict=adapter)
        blocks = [chain.soft(head,v) for v in wires]
        broken = [chain.soft(head,chain.displace(v)) for v in wires[:3]]
        targets = rows[:,64:]
        contexts = chain.combine(blocks,broken,lm.table(rows[:,48:64]))
        for layout,context in [('1',blocks[-1]),*contexts]:
            chain.causal(lm,context[:256],targets[:256,:8])
            save(k+layout,*chain.query(lm,context,targets))


def frozen(models,senders,heads,cfg):
    chain.prior.immutable(models,cfg)
    for bucket,stamp in ((heads,'receivers'),(senders,'senders')):
        assert all(bridge.state(v)==cfg[stamp][k] for k,v in bucket.items())
        assert all(not p.requires_grad and p.grad is None for v in bucket.values() for p in v.parameters())


def main(mode,out,root):
    torch.cuda.set_per_process_memory_fraction(.52)
    out.mkdir(exist_ok=True,parents=True)
    preflight,verify = mode=='preflight',mode=='verify'
    cfg,p,q,models,heads,senders,panels,marks,train,pilot = sources(root,out,preflight)
    lm = models['B']
    setup = out/'setup.json'
    score.checks()
    if preflight:
        replay(models,senders,heads,panels,marks,cfg,p,q)
        x = train[:256]
        bank = torch.stack(list(packets('Joint',models,senders,x,cfg)),1)
        fit.gradient_checks(lm,heads['Joint'].predict,bank,x[:,64:])
        with torch.no_grad():
            prefix = fit.encoding(heads['Joint'].predict,bank.float())
            chain.causal(lm,prefix,x[:,64:])
        frozen(models,senders,heads,cfg)
        counts = dict(stories=12288,candidates=1751626,offsets=1048576,pilot=512,replay=56,
                      language=2,gradients=4,immutable=4,labels=1024,causal=256,decisions=3)
        cfg['observations'] = observations(SPEC,{k:(0,v) for k,v in counts.items()})
        print('All prerequisites passed')
        return write(setup,cfg)
    previous = load(setup)
    assert previous.pop('observations') and previous==cfg
    training,prices,raw = {},{},{}
    for name,data in panels.items():
        costs = prices[name] = {}
        refs = ['Raw'+str(i) for i in (8,16,22,32,64)]
        for label in refs+[w+l for w in score.WRITERS for l in score.LAYOUTS]:
            with np.load(q/(name+label+'.npz')) as z:
                costs[label] = (z['direct_total']-z['direct_chosen'])/np.log(2.)
        rows = gpu(data.astype('i8'))
        rec,costs['Raw2'] = chain.query(lm,lm.table(rows[:,62:64]),rows[:,64:])
        raw[name+'Raw2'] = store(out,name+'Raw2',rec,verify)[0]
    for w in score.WRITERS:
        print(w,'preparing training inputs')
        bank = host_bank(packets(w,models,senders,train,cfg),len(train))
        wire = torch.stack(list(packets(w,models,senders,pilot,cfg)),1)
        layers,meta = fit.fit(out,verify,w,heads[w].predict,lm,bank,train[:,64:],
                              wire,pilot[:,64:72])
        del bank
        training.update(meta)
        for name,data in panels.items():
            def save(label,record,price):
                prices[name][w+label] = price
                raw[name+w+label] = store(out,name+w+label,record,verify)[0]
            rows = gpu(data.astype('i8'))
            wires = list(packets(w,models,senders,rows,cfg))
            evaluate(rows,lm,wires,layers,save)
        frozen(models,senders,heads,cfg)
        print(w,'readers complete. Peak memory in bytes',torch.cuda.max_memory_reserved())
    reports = {k:score.evaluate(v,marks[k]) for k,v in prices.items()}
    totals = score.combine(reports)
    s = dict(setup=digest(setup),raw=raw,reports=reports,training=training,
             decision=totals['joint']['JointBlend'],**totals)
    if verify:
        assert s==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),s)
    print(totals)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
