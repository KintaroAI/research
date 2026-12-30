"""F283. A shared contrastive reader for frozen 16-ID and 64-ID Mean packets."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

import bridge_probe as probe
from bridge_probe import BATCH,CHECKS,FIELDS,FITS,RESERVED,SEED,SPLITS,TRAIN,signature
import synopsis_gallery as gallery
import subword_consequence as fit
import subword_contrast as loss
import subword_matched as matched
import subword_open as frozen
from subword_codec import restore
from subword_common import HERE,bind,digest,load,observations,vector,write

SPEC = HERE.parent/'tasks/00271-subword-bridge.json'
MODULES = [*loss.old.MODULES,'subword_open','subword_tree','subword_precision','subword_recursion',
           'subword_dense','subword_contrast','contrast_probe','subword_matched','synopsis_gallery',
           'audit276','subword_bridge','bridge_probe','audit283','test_subword_bridge']


def fresh():
    torch.manual_seed(SEED)
    return fit.Projector().cuda()


def state(model):
    return signature(vector(model).cpu().numpy())


def inputs(f257,f263,f276,f278,f281):
    meta = bind(f257,SPEC,MODULES)
    assert '4090' in meta['device'] and frozen.BATCH==32 and BATCH==fit.BATCH==matched.BATCH
    assert torch.get_float32_matmul_precision()=='highest' and loss.TEMPERATURE==.10
    for n,path in [(263,f263),(278,f278),(276,f276),(281,f281)]:
        rec = load(path/'verified.json')
        cfg = load(path/'setup.json')
        assert rec==load(path/'scores.json') and rec['setup']==digest(path/'setup.json')
        assert cfg['f257']==meta['f257']
        if n in (276,281):
            assert cfg['f278']==meta['f278']
        if n==263:
            assert rec['updates']['Mean']['weights']==digest(path/'Mean.pt')
        if n==276:
            assert cfg['f263']==meta['f263'] and cfg['code']['subword_open']==meta['code']['subword_open']
        if n in (276,278):
            for k,h in rec['raw'].items():
                assert digest(path/(k+'.npz' if n==276 else k))==h
        if n in (278,281):
            assert rec['decision']=='success'
        if n==281:
            assert rec['raw']==digest(path/'pairs.npz')
        meta[f'f{n}'] = digest(path/'verified.json')
    model = frozen.reader('Mean',None,f263,None).requires_grad_(False)
    meta.update(initial=state(fresh()),order=signature(probe.schedule()),frozen=fit.frozen_hash(model))
    return meta,model,probe.fields(f281)


def archive(model,f257,f276,f278):
    """Regenerate Mean messages, both mean-root readouts and validation packets from scratch."""
    bank = dict(val=frozen.calibration('Mean',model,f257))
    for split in SPLITS:
        bank[split] = frozen.extract('Mean',model,*gallery.load_fields(f278,split))
    for split,features in bank.items():
        with np.load(f276/f'Mean-{split}.npz') as ref:
            for k,x in features.items():
                np.testing.assert_array_equal(x,ref[k])
    return bank


def references(f257,f276,f278):
    """Recount every F276 view on the SAME labeled episodes and the lexical rules."""
    prior = load(f276/'verified.json')['views']
    lexical = load(f278/'verified.json')['lexical']
    freq = load(f257/'verified.json')['splits']['train']['frequencies']
    pieces = [bytes.fromhex(x) for x in load(f257/'pieces.json')]
    for split in SPLITS:
        labels = gallery.load_labels(f278,split)
        q,p = gallery.load_fields(f278,split)
        assert gallery.lexical(q,p,labels,pieces,freq)==lexical[split]
        assert set(prior[split])==set(frozen.NAMES)
        for name in frozen.NAMES:
            with np.load(f276/f'{name}-{split}.npz') as data:
                for k,rec in prior[split][name].items():
                    assert gallery.evaluate(data[k],labels)==rec
    return prior,{s:lexical[s] for s in SPLITS}


def batch(cache,name,i):
    y = cache['Next' if name=='Next' else 'Synopsis'][i]
    return cache['Passage'][i],y.roll(1,0) if name=='Shift' else y


def preflight(meta,model,ids,f257,f276,f278,f281):
    order = probe.schedule().reshape(8,TRAIN)
    assert all(np.array_equal(np.sort(x),np.arange(RESERVED,TRAIN+RESERVED)) for x in order)
    tests = load(f281/'verified.json')['lexical']
    for k in FIELDS[1:]:
        assert matched.lexical(ids[k][:RESERVED],ids['Passage'][:RESERVED])==tests[k]
    eye = np.eye(4)
    t = np.arange(4)[None,:]
    labels = dict(truth=t,rival=t[:,[1,0,3,2]],exact=np.ones((1,4),bool))
    for p,goal in [(eye,1.),(eye*0,.25),(np.roll(eye,1,0),0.)]:
        assert gallery.evaluate(probe.similarities(eye,p),labels)['four']['estimate']==goal
    loss.analytic('cuda')
    archive(model,f257,f276,f278)
    q,p = gallery.load_fields(f278,'hard_pilot')
    seen = frozen.extract('Mean',model,q,p)
    q[:,1:],p[:,1:] = 0,0
    changed = frozen.extract('Mean',model,q,p)
    for k in seen:
        np.testing.assert_array_equal(seen[k].reshape(4,4,-1)[:,0],changed[k].reshape(4,4,-1)[:,0])
    q.fill(0)
    p.fill(0)
    for side,d in [('q',1),('p',3)]:
        saved = seen[side+'wire'].copy()
        seen[side+'wire'].fill(0)
        np.testing.assert_array_equal(frozen.receive(model,saved,16,d)[1],seen[side+'p'])
        np.testing.assert_array_equal(fit.key_wire(fresh(),saved),
                                      fit.key_wire(fresh(),np.roll(saved,1,0)).take(
                                          (np.arange(len(saved))+1)%len(saved),axis=0))
    cache = {}
    for k in FIELDS:
        packet = frozen.send(model,ids[k][RESERVED],16)[0]
        probe.vectors(packet)
        cache[k] = restore(packet,'cuda').unsqueeze(0)
    shifted = batch(cache,'Shift',0)[1]
    assert torch.equal(shifted.roll(-1,0),cache['Synopsis'][0])
    assert (shifted!=cache['Synopsis'][0]).flatten(1).any(1).all()
    for name in FITS:
        for rate in (0.,.001):
            m = fresh()
            assert state(m)==meta['initial']
            opt = torch.optim.AdamW(m.parameters(),lr=rate)
            l,norm = loss.step(m,opt,*batch(cache,name,0))
            assert torch.isfinite(l) and norm>0 and (state(m)==meta['initial'])==(rate==0)
    assert fit.frozen_hash(model)==meta['frozen']
    counts = dict(train=TRAIN*BATCH,held=RESERVED*BATCH,reference=3,oracle=3,contrast=3,
                  shift=BATCH,source=2,wire=2,gradients=2,updates=6)
    meta['observations'] = observations(SPEC,{k:(0,n) for k,n in counts.items()})


def encode(model,ids,verify):
    """One field at a time. The training packet arrays exist only in memory.

    Keep the writer's original 32-row calls. Hash training bytes in F281 row order,
    before casting for the GPU. Verification re-encodes every field.
    """
    held,training,hashes = {},{},{}
    for k in FIELDS:
        rows = ids[k]
        packet = np.empty((*rows.shape[:2],1024),dtype='u1')
        for i in range(0,len(rows),16):
            part = rows[i:i+16].reshape(-1,rows.shape[-1])
            block = frozen.send(model,part,16)[0]
            probe.vectors(block)
            packet[i:i+16] = block.reshape(-1,BATCH,1024)
        hashes[k] = signature(packet[RESERVED:])
        held[k] = packet[:RESERVED].reshape(-1,1024).copy()
        if not verify:
            training[k] = torch.from_numpy(packet[RESERVED:].view('<f2').reshape(TRAIN,BATCH,2,256)).to(
                device='cuda',dtype=torch.float32)
        print('cache',k,hashes[k],flush=True)
    return held,training,hashes


def projects(model,fields):
    return {k:fit.key_wire(model,v) for k,v in fields.items()}


def diagnostic(packets):
    v = {k:probe.vectors(x) for k,x in packets.items()}
    return dict(spread={k:probe.spread(x) for k,x in v.items()},
                **{k:probe.held_scores(probe.similarities(v[k],v['Passage'])) for k in FIELDS[1:]})


def save_weights(path,models):
    with path.open('xb') as f:
        torch.save({k:m.state_dict() for k,m in models.items()},f)


def train(out,cache,held,meta,verify):
    """Reserved records only enter diagnostic(). No optimizer state or selections travel across fits."""
    before = time.monotonic()
    order = probe.schedule()
    models = {n:fresh() for n in FITS}
    for m in models.values():
        assert state(m)==meta['initial']
    opts = {n:torch.optim.AdamW(m.parameters(),lr=.001) for n,m in models.items()}
    assert all(not opt.state for opt in opts.values())
    log = torch.empty((len(order),len(FITS),2),device='cuda')
    if verify:
        with np.load(out/'updates.npz') as updates:
            log.copy_(torch.from_numpy(updates['log']))
    traces,history,weights = {},{},{}
    for i in range(len(order)+1):
        if i and not verify:
            for j,n in enumerate(FITS):
                log[i-1,j] = loss.step(models[n],opts[n],*batch(cache,n,order[i-1]-RESERVED))
        if i not in CHECKS:
            continue
        assert torch.isfinite(log[:i]).all() and (log[:i,:,1]>0).all()
        path = out/f'maps-{i}.pt'
        if verify:
            snapshots = torch.load(path,map_location='cpu',weights_only=True)
            assert set(snapshots)==set(FITS)
            for n in FITS:
                models[n].load_state_dict(snapshots[n])
        else:
            save_weights(path,models)
        weights[str(i)] = digest(path)
        current = history[str(i)] = {}
        for n in FITS:
            wires = projects(models[n],held)
            traces.update({f'{n}_{i}_{k}':w for k,w in wires.items()})
            current[n] = diagnostic(wires)
            if not i:
                assert state(models[n])==meta['initial'] and current[n]==current['Next']
        print(i,{n:[round(current[n][k]['estimate'],4) for k in FIELDS[1:]] for n in FITS})
    raw = frozen.store(out,'updates',dict(order=order,log=log.cpu().numpy(),**traces),verify)
    elapsed = load(out/'scores.json')['training']['seconds'] if verify else time.monotonic()-before
    return models,dict(seconds=elapsed,steps=len(order),raw=raw,history=history,weights=weights)


def evaluate(out,models,packets,f278,verify):
    """Save separate detail and search packets. The readout targets never enter a key."""
    raw,views = {},{s:{} for s in SPLITS}
    for n in ('Raw',*FITS):
        def keys(split):
            x = {k:packets[split][k] for k in ('qwire','pwire')}
            return x if n=='Raw' else projects(models[n],x)
        val = keys('val')
        raw[n+'-val'] = frozen.store(out,n+'-val',val,verify)
        cal = {k:probe.vectors(val[k+'wire']) for k in 'qp'}
        for s in SPLITS:
            wire = keys(s)
            q,p = gallery.load_fields(f278,s)
            detail = dict(query=packets[s]['qp'],passage=packets[s]['pp'])
            record,arrays = probe.search(probe.vectors(wire['qwire']),probe.vectors(wire['pwire']),
                                        cal,gallery.load_labels(f278,s),dict(query=q,passage=p),detail)
            if n=='Raw':
                arrays.update(qp=detail['query'],pp=detail['passage'])
            views[s][n] = record
            tag = n+'-'+s
            raw[tag] = frozen.store(out,tag,dict(**wire,**arrays),verify)
            print(tag,record['key'].get('two',record['key']['four'])['estimate'])
    return views,raw


def main(mode,out,f257,f263,f276,f278,f281):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    meta,model,ids = inputs(f257,f263,f276,f278,f281)
    if mode=='preflight':
        out.mkdir(exist_ok=True,parents=True)
        preflight(meta,model,ids,f257,f276,f278,f281)
        return write(out/'setup.json',meta)
    setup = load(out/'setup.json')
    assert setup.pop('observations') and setup==meta
    verify = mode=='verify'
    prior,lexical = references(f257,f276,f278)
    packets = archive(model,f257,f276,f278)
    start = time.monotonic()
    held,cache,hashes = encode(model,ids,verify)
    elapsed = load(out/'scores.json')['encode_seconds'] if verify else time.monotonic()-start
    held_raw = frozen.store(out,'Raw-held',held,verify)
    if verify:
        assert hashes==load(out/'scores.json')['cache']
    models,training = train(out,cache,held,meta,verify)
    assert fit.frozen_hash(model)==meta['frozen']
    views,raw = evaluate(out,models,packets,f278,verify)
    raw['Raw-held'] = held_raw
    effects = {}
    for s in SPLITS:
        assert views[s]['Raw']['key']==prior[s]['Mean']['Root']
        effects[s] = probe.paired(views[s],prior[s],lexical[s])
    diagnostics = dict(Raw=diagnostic(held),**training['history'][str(CHECKS[-1])])
    vs = {n:{other:{k:probe.held_difference(first[k],second[k]) for k in FIELDS[1:]}
                 for other,second in diagnostics.items() if n!=other}
          for n,first in diagnostics.items() if n!='Raw'}
    verdict = probe.decision(views['hard']['Synopsis']['key'],effects['hard']['Synopsis'])
    result = dict(setup=digest(out/'setup.json'),training=training,cache=hashes,encode_seconds=elapsed,
                  raw=raw,views=views,paired=effects,lexical=lexical,references=prior,
                  held=diagnostics,held_paired=vs,held_lexical=load(f281/'verified.json')['lexical'],**verdict)
    print(verdict)
    if verify:
        assert result==load(out/'scores.json')
        write(out/'verified.json',result)
    else:
        write(out/'scores.json',result)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==8
    main(sys.argv[1],*map(Path,sys.argv[2:]))
