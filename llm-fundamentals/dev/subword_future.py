"""F273. Learn the F265 map from adjacent frozen messages or matched rotated futures."""
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

import future_probe as probe
import subword_consequence as fit
import subword_events_run as reader
import subword_gallery as gallery
import subword_prior as prior
import subword_return as world
import subword_natural as natural
from future_probe import ARMS, BATCH, CHECKS, HERE, SEED, SPEC, sha, values
from subword_codec import payload, restore
from subword_common import bind, digest, load, observations, vector, write
from subword_slots import panel

MODULES = [*natural.MODULES,'subword_consequence','subword_return','subword_prior',
           'audit259','audit260','audit261','future_probe','subword_future','audit273','test_subword_future']
CHUNK = 32*BATCH
ARCHIVES = {
    260:'dabc11ecd0bcedc54fb4398109ab9f29db61655f8c03ca8290afde6bb78dd7a0',
    267:'e160041d4b37472a32078a680cc72ae54f1c9cf46a102b2bf8f0206050fb22e2',
    269:'78dd0c9eb888440327d6d3e7da33645bf71400f18891ffaa6cc028553eed1b40'}


def fresh():
    torch.manual_seed(SEED)
    return fit.Projector().cuda()


def save(path, values, verify=False):
    if verify:
        with np.load(path) as recorded:
            assert set(values) == set(recorded)
            for name,x in values.items():
                np.testing.assert_array_equal(x,recorded[name])
    else:
        with path.open('xb') as f:
            np.savez(f,**values)
    return digest(path)


def sources(f257,f259,f260,f267,f269,cache):
    setup = bind(f257,SPEC,MODULES)
    assert '3090' in setup['device'] and BATCH == fit.BATCH == 256
    old,roles = reader.bindings(f257,f259,cache)
    assert all(load(f260/'setup.json')[k] == v for k,v in old.items())
    setup.update(f259=old['f259'],weights=old['weights']['Vector'],
                 initial=sha(vector(fresh()).cpu().numpy()))
    pieces = [bytes.fromhex(x) for x in load(f257/'pieces.json')]
    panels = dict(roles=roles['report'])
    bank, decoded, archive = {},{},{}
    for n,key,folder in [(260,'roles',f260),(267,'synthetic',f267),(269,'natural',f269)]:
        record, cfg = load(folder/'verified.json'),load(folder/'setup.json')
        assert record == load(folder/'scores.json') and record['setup'] == digest(folder/'setup.json')
        assert cfg['f257'] == setup['f257'] and cfg['f259'] == setup['f259']
        assert cfg['weights']['Vector'] == setup['weights']
        for name,value in cfg['code'].items():
            assert digest(HERE/(name+'.py')) == value,name
        setup[f'f{n}'] = digest(folder/'verified.json')
        assert setup[f'f{n}'] == ARCHIVES[n]
        archive[key] = record['arms']['Vector']
        if n != 260:
            assert digest(folder/'panel.npz') == record['raw']['panel']
            with np.load(folder/'panel.npz') as p:
                ids = p['ids']
                texts = tuple(b''.join(pieces[t] for t in x).decode() for x in ids)
                panels[key] = gallery.Panel(ids,pieces,texts,cfg['panel'])
                if n == 269:
                    panels['pool'] = p['pool']
                    np.testing.assert_array_equal(p['strict'],probe.natural.STRICT)
                    assert cfg['f268'] == probe.natural.PANEL_SHA
                else:
                    assert texts == tuple(p['texts']) == gallery.render()
        assert record['raw']['Vector'] == digest(folder/'Vector.npz')
        with np.load(folder/'Vector.npz') as f:
            bank[key],decoded[key] = f['wire'],f['decoded']
            if n != 260:
                np.testing.assert_array_equal(bank.setdefault('text',f['val_wire']),f['val_wire'])
    order,training,setup['schedule'] = probe.schedule(f257)
    return setup,order,training,bank,panels,decoded,archive


def check_archive(frozen,f257,bank,panels,decoded,archive):
    """Validate every original archive independently of predictor quality."""
    np.testing.assert_array_equal(bank['text'],reader.send(frozen,panel(f257,'validation')))
    for k,y in decoded.items():
        np.testing.assert_array_equal(bank[k],reader.send(frozen,panels[k].ids))
        v,readout = reader.read(frozen,bank[k])
        np.testing.assert_array_equal(v,values(bank[k]))
        np.testing.assert_array_equal(y,readout.reshape(y.shape))
    raw = probe.search(bank,panels,decoded)
    assert raw['natural'] == archive['natural']['message']
    assert raw['synthetic'] == archive['synthetic']['message']
    assert raw['roles'] == archive['roles']


@torch.no_grad()
def encode(frozen, ids):
    """Both arms share this one encoding. The target never participates in a source span."""
    assert len(ids)%BATCH == 0 and ids.shape[1] == 16
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda',dtype=torch.bfloat16):
        pairs = []
        for side in np.split(ids,2,axis=1):
            x = torch.as_tensor(np.ascontiguousarray(side,dtype='i8'),device='cuda')
            pairs.append(torch.cat([frozen.encode(b) for b in x.split(BATCH)]))
    return pairs


def targets(y):
    """Shift within each minibatch, including the first and last minibatches of a chunk."""
    return y.reshape(-1,BATCH,2,256).roll(1,dims=1).reshape(y.shape)


def preflight(out,setup,frozen,order,ids):
    setup['controls'] = probe.qualify()
    fit.analytic()
    x,y = encode(frozen,ids[:BATCH])
    test = np.asarray(ids[:BATCH],dtype='i8')
    for a,b in zip((x,y),np.split(test,2,axis=1),strict=True):
        assert torch.equal(a,restore(reader.send(frozen,b),'cuda'))
    changed = targets(y)
    assert torch.equal(changed,y[torch.arange(-1,BATCH-1,device='cuda')])
    assert (changed != y).any()
    source = payload(x.cpu().numpy())
    for k,label in zip(ARMS,(y,changed),strict=True):
        model = fresh()
        opt = torch.optim.AdamW(model.parameters(),lr=0.)
        first = vector(model)
        assert sha(first.cpu().numpy()) == setup['initial'] and not opt.state
        for rate in (0.,.001):
            opt.param_groups[0]['lr'] = rate
            result = fit.update(model,opt,x,label)
            assert torch.isfinite(result).all() and (result>0).all()
            assert torch.equal(first,vector(model)) == (rate == 0)
        assert all(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters())
        before = fit.key_wire(model,source)
        original = label.clone()
        label.zero_()
        after = fit.key_wire(model,source)
        label.copy_(original)
        assert np.array_equal(before,after)
        assert np.array_equal(gallery.cosine(values(before)),gallery.cosine(values(after)))
    setup['starts'] = save(out/'starts.npz',order)
    assert setup['frozen_state'] == fit.frozen_hash(frozen)
    counts = dict(train=len(order['train']),held=len(order['validation'])+len(order['report']),
                  bound=3,oracle=3,shift=BATCH,source=2,wire=2,updates=4)
    setup['observations'] = observations(SPEC,{k:(0,n) for k,n in counts.items()})
    write(out/'setup.json',setup)
    print(setup['observations'])


def stream(frozen,ids,sums,unchanged,hashes):
    """Keep a short trace per chunk and release both message arrays after use."""
    for j,start in enumerate(range(0,len(ids),CHUNK)):
        x,y = encode(frozen,ids[start:start+CHUNK])
        assert x.shape == y.shape == (CHUNK,2,256)
        other = targets(y)
        sums[j] = y.sum(0,dtype=torch.float64).cpu().numpy()
        unchanged[j] = (y==other).flatten(1).all(1).sum().item()
        hashes[j] = [sha(t.half().cpu().numpy()) for t in (x,y)]
        yield x,y,other


def train(out,frozen,ids,validation,initial,replay=None):
    """Only adjacent IDs from the training split enter the updates."""
    start = time.monotonic()
    models = {k:fresh() for k in ARMS}
    assert all(sha(vector(m).cpu().numpy())==initial for m in models.values())
    path = out/'updates.npz'
    chunks = len(ids)//CHUNK
    trace = dict(sums=np.empty((chunks,2,256)),unchanged=np.empty(chunks,dtype='i8'),
                 hashes=np.empty((chunks,2),dtype='S64'))
    batches = stream(frozen,ids,**trace)
    if replay is not None:
        # Reconstruct all writer bytes, without repeating optimization.
        for _ in batches:
            pass
        assert replay['raw'] == digest(path)
        with np.load(path) as f:
            for key,item in trace.items():
                np.testing.assert_array_equal(f[key],item)
            for name, model in models.items():
                checkpoint = out/(name+'.pt')
                assert digest(checkpoint) == replay['weights'][name]
                model.load_state_dict(torch.load(checkpoint,weights_only=True,map_location='cpu'))
                keys = fit.key_wire(model,validation[0])
                np.testing.assert_array_equal(keys,f[f'{name}_{CHECKS[-1]}'])
                assert probe.history(keys,validation[1]) == replay['history'][name][str(CHECKS[-1])]
        return models,replay,trace['sums'].sum(axis=0)/len(ids)
    assert not path.exists() and not list(out.glob('*.pt'))
    opts = {k:torch.optim.AdamW(m.parameters(),lr=.001) for k,m in models.items()}
    assert all(not opt.state for opt in opts.values())
    history = {k:{} for k in ARMS}
    log = torch.empty((CHECKS[-1],2,2),device='cuda')

    def validate(i):
        for k,m in models.items():
            keys = trace[f'{k}_{i}'] = fit.key_wire(m,validation[0])
            history[k][str(i)] = probe.history(keys,validation[1])
        print(i,[history[k][str(i)] for k in ARMS],flush=True)

    validate(0)
    i = 0
    for x,y,other in batches:
        for start_row in range(0,CHUNK,BATCH):
            rows = slice(start_row,start_row+BATCH)
            for j,k in enumerate(ARMS):
                log[i,j] = fit.update(models[k],opts[k],x[rows],(y,other)[j][rows])
            i += 1
        if i in CHECKS:
            assert torch.isfinite(log[:i]).all()
            validate(i)
    assert i == CHECKS[-1]
    torch.cuda.synchronize()
    elapsed = time.monotonic()-start
    trace['log'] = log.cpu().numpy()
    raw = save(path,trace)
    weights = {}
    for k,m in models.items():
        target = out/(k+'.pt')
        torch.save(m.state_dict(),target)
        weights[k] = digest(target)
    info = dict(parameters=vector(models['Future']).numel(),steps=i,history=history,
                raw=raw,seconds=elapsed,weights=weights,unchanged=int(trace['unchanged'].sum()))
    return models,info,trace['sums'].sum(axis=0)/len(ids)


def evaluate(out,models,bank,panels,decoded,archive,target,mean,ids,verify):
    arms,balances,continuation,raw = {},{},{},{}
    for name,m in [('Raw',None),*models.items()]:
        # The query and each candidate go through the same pointwise map.
        keys = bank if m is None else {k:fit.key_wire(m,a) for k,a in bank.items()}
        if m is not None:
            raw[name] = save(out/(name+'.npz'),keys,verify)
        continuation[name] = keys['report']
        arms[name] = probe.search(keys,panels,decoded)
        if name == 'Raw':
            assert arms[name]['natural'] == archive['natural']['message']
        else:
            z = values(keys['natural'])-values(keys['text']).mean(0,dtype='f8')
            arms[name]['examples'] = natural.examples(panels['natural'],dict(decoded=decoded['natural']),
                                                      gallery.cosine(z))
        balances[name] = prior.balance(world.raw_fields(keys['roles'],keys['text']))
    temporal = probe.temporal(continuation,target,mean,ids)
    paired = probe.paired(arms,archive['natural'],panels['roles'],balances)
    gates,decision = probe.decision(temporal,arms['Future'],paired)
    return dict(raw=raw,temporal=temporal,arms=arms,paired=paired,checks=gates,decision=decision)


def main(mode,out,f257,f259,f260,f267,f269,cache):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    setup,order,data,bank,panels,decoded,archive = sources(f257,f259,f260,f267,f269,cache)
    frozen = reader.frozen(f259,'Vector').requires_grad_(False)
    setup['frozen_state'] = fit.frozen_hash(frozen)
    out.mkdir(parents=True,exist_ok=True)
    if mode == 'preflight':
        check_archive(frozen,f257,bank,panels,decoded,archive)
        return preflight(out,setup,frozen,order,data['train'])
    verify = mode == 'verify'
    saved = load(out/'setup.json')
    assert saved.pop('observations') and saved.pop('controls') == probe.qualify()
    setup['starts'] = save(out/'starts.npz',order,True)
    assert setup == saved
    old = load(out/'scores.json') if verify else None
    if verify:
        check_archive(frozen,f257,bank,panels,decoded,archive)
    validation = tuple(reader.send(frozen,np.ascontiguousarray(x,dtype='i8'))
                       for x in np.split(data['validation'],2,axis=1))
    models,training,mean = train(out,frozen,data['train'],validation,setup['initial'],
                                 old['training'] if verify else None)
    bank['report'],target = [reader.send(frozen,np.ascontiguousarray(x,dtype='i8'))
                             for x in np.split(data['report'],2,axis=1)]
    held = dict(source=bank['report'],target=target,mean=mean,
                validation=validation[0],validation_target=validation[1])
    files = save(out/'held.npz',held,verify)
    result = evaluate(out,models,bank,panels,decoded,archive,target,mean,data['report'],verify)
    assert setup['frozen_state'] == fit.frozen_hash(frozen)
    result.update(training=training,held=files,setup=digest(out/'setup.json'))
    if verify:
        assert old == result
        write(out/'verified.json',result)
    else:
        write(out/'scores.json',result)
    print(result['checks'],result['decision'])


if __name__ == '__main__':
    assert __debug__ and len(sys.argv)==9
    main(sys.argv[1],*map(Path,sys.argv[2:]))
