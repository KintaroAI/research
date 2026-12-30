"""F265. A predictive search key over a frozen archive of exact event descriptions."""
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import audit259
import subword_events as events
import subword_events_run as probe
import subword_prior as prior
import subword_return as world
from subword_codec import payload, restore
from subword_common import bind, digest, load, observations, vector, write
from subword_slots import panel
from subword_return import ARMS, BATCH, CHECKS, SEED, SPEC, sha


def bindings(f257,f259,f260,cache):
    setup = bind(f257,SPEC,['subword_slots','subword_codec','subword_events','subword_events_run',
                            'subword_prior','audit259','audit260','audit261','subword_return',
                            'subword_consequence','audit265','test_subword_consequence'])
    old,panels = probe.bindings(f257,f259,cache)
    assert '3090' in setup['device']
    saved = load(f260/'setup.json')
    assert all(saved[k] == v for k,v in old.items())
    result = load(f260/'verified.json')
    assert result == load(f260/'scores.json') and result['setup'] == digest(f260/'setup.json')
    assert digest(f260/'Vector.npz') == result['raw']['Vector']
    report = panels['report']
    splits,meta = world.build(f257,cache,report)
    setup.update(f259=old['f259'],f260=digest(f260/'verified.json'),data=meta,
                 weights=old['weights']['Vector'],panel=report.audit,
                 starts=sha(world.schedule()),initial=sha(vector(fresh()).cpu().numpy()))
    return setup,report,splits


class Projector(nn.Module):
    """The only learned component. One complete, signed source payload enters each row."""
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(512,512),nn.GELU(),nn.Linear(512,512))

    def forward(self, x):
        z = self.layers(16*x.reshape(-1,512))
        return F.normalize(z.reshape(-1,2,256),dim=-1).half().float()


def fresh():
    torch.manual_seed(SEED)
    return Projector().cuda()


def frozen_hash(model):
    tensors = list(model.parameters())+list(model.buffers())
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    return sha(torch.cat([t.detach().flatten() for t in tensors]).cpu().numpy())


@torch.no_grad()
def key_wire(model,source):
    """Apply the same per-row map with no context from the rest of the archive."""
    x = restore(source,'cuda')
    keys = torch.cat([model(chunk) for chunk in x.split(BATCH)])
    wire = payload(keys.cpu().numpy())
    assert torch.isfinite(keys).all() and torch.equal(keys,restore(wire,x.device))
    return wire


@torch.no_grad()
def freeze(frozen,f257,f260,splits,report):
    """Materialize immutable records, separating text from messages before any fitting."""
    bank = {}
    for part,rows in splits.items():
        for name,ids in rows.items():
            key = part+'_'+name
            buf = probe.send(frozen,ids)
            vectors,dec = probe.read(frozen,buf)
            np.testing.assert_array_equal(vectors,world.values(buf))
            bank[key] = buf
            bank[key+'_read'] = dec.reshape(ids.shape)
    bank['text'] = probe.send(frozen,panel(f257,'validation'))
    old = load(f260/'verified.json')['arms']['Vector']
    with np.load(f260/'Vector.npz') as saved:
        raw = world.raw_fields(bank['report_Source'],bank['text'])
        raw.update(wire=bank['report_Source'],decoded=bank['report_Source_read'],codes=np.empty(0,'i8'))
        for key,x in raw.items():
            assert np.array_equal(x,saved[key]),key
        assert probe.score(report,raw) == old
    return bank


def open_detail(frozen,archive,addresses):
    """The only handoff from retrieval is a physical address. No re-encoding here."""
    selected = archive[addresses.ravel()]
    _,y = probe.read(frozen,selected)
    return y.reshape(*addresses.shape,8)


def exchange(frozen,raw,archive,reference):
    queries = world.directions(raw)
    same,_ = world.addresses(queries,queries)
    swapped,_ = world.addresses(queries,queries[:,:,::-1])
    other = archive.reshape(-1,2,1024)[:,::-1].reshape(-1,1024)
    decoded = dict(opened=open_detail(frozen,archive,same),
                   keys_opened=open_detail(frozen,archive,swapped),
                   detail_opened=open_detail(frozen,other,same))
    checks = world.intervention(raw,reference,**decoded)
    return decoded,checks


def update(model,optimizer,x,y):
    optimizer.zero_grad(set_to_none=True)
    loss = F.mse_loss(model(x),y)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    return torch.stack((loss.detach(),norm))


def analytic():
    target = torch.zeros((2,2,256),device='cuda')
    target[:,:,0] = 1.
    damaged = target.clone()
    damaged[1,1,0] = -1.
    assert F.mse_loss(damaged,target).item() == 4/1024
    assert torch.equal(restore(payload(damaged.cpu().numpy()),'cuda'),damaged)


def preflight(out,setup,frozen,bank,splits):
    analytic()
    setup['controls'] = world.known(bank,splits)
    source = bank['validation_Source']
    # Disposable instances exercise the real two update paths on training data only.
    signatures = {}
    for name in ARMS:
        model = fresh()
        opt = torch.optim.AdamW(model.parameters(),lr=.001)
        x,y = [restore(bank['train_'+k][:2*BATCH],'cuda') for k in ('Source',name)]
        start = vector(model)
        assert sha(start.cpu().numpy()) == setup['initial'] and not opt.state
        for i,rate in enumerate((0.,.001)):
            opt.param_groups[0]['lr'] = rate
            run = slice(i*BATCH,(i+1)*BATCH)
            values = update(model,opt,x[run],y[run])
            assert torch.isfinite(values).all() and values[1]>0
            assert torch.equal(start,vector(model)) == (rate == 0)
        assert all(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters())
        wire = key_wire(model,source)
        center = key_wire(model,bank['text'])
        raw = world.raw_fields(wire,center)
        z = world.directions(raw)
        addresses = world.addresses(z,z)[0]
        target = bank['validation_'+name]
        before = target.copy()
        target[:] = np.roll(target,1,axis=0)
        assert not np.array_equal(before,target)
        second = key_wire(model,source)
        assert np.array_equal(wire,second)
        q = world.directions(world.raw_fields(second,center))
        assert np.array_equal(addresses,world.addresses(q,q)[0])
        target[:] = before
        _,controls = exchange(frozen,raw,source,bank['validation_Source_read'])
        assert controls['addresses_changed'] > 0 and controls['output_changed_on_detail_swap'] > 0
        signatures[name] = dict(**controls,wire=sha(wire))
    counts = dict(split=9216,frequency=1152,bound=4216,oracle=2,source=2,
                  address=2,read=4216,wire=2,updates=4)
    path = out/'frozen.npz'
    assert not path.exists()
    np.savez(path,**bank)
    setup.update(controls_validation=signatures, frozen=digest(path),
                 observations=observations(SPEC,{k:(0,n) for k,n in counts.items()}))
    assert setup['frozen_state'] == frozen_hash(frozen)
    write(out/'setup.json',setup)
    print(setup['observations'],setup['controls']['direct']['report'],signatures)


def train(out,source,targets,validation,validation_targets,text,initial):
    """No report rows, actor IDs, roles or raw clauses are passed to this function."""
    order = world.schedule()
    indices = torch.as_tensor(order,device='cuda')
    x = restore(source,'cuda')
    y = {k:restore(targets[k],'cuda') for k in ARMS}
    models = {k:fresh() for k in ARMS}
    opts = {k:torch.optim.AdamW(m.parameters(),lr=.001) for k,m in models.items()}
    log = torch.empty((2000,len(ARMS),2),device='cuda')
    for k in ARMS:
        assert not opts[k].state and sha(vector(models[k]).cpu().numpy()) == initial
    history = {k:{} for k in ARMS}
    snapshots = {}
    torch.cuda.synchronize()
    start = time.monotonic()
    for i in range(2001):
        if i:
            batch = indices[i-1]
            for j,k in enumerate(ARMS):
                log[i-1,j] = update(models[k],opts[k],x[batch],y[k][batch])
        if i in CHECKS:
            assert torch.isfinite(log[:i]).all()
            for k in ARMS:
                keys = snapshots[f'{k}_keys_{i}'] = key_wire(models[k],validation)
                center = snapshots[f'{k}_text_{i}'] = key_wire(models[k],text)
                history[k][str(i)] = world.calibration(keys,center,validation_targets[k])
                print(k,i,history[k][str(i)],flush=True)
            if i == 500 and history['Order']['500']['same_order'] < .80:
                break
    torch.cuda.synchronize()
    seconds = time.monotonic()-start
    path = out/'updates.npz'
    np.savez(path,order=order[:i],log=log[:i].cpu().numpy(),**snapshots)
    saved = {}
    for k,m in models.items():
        checkpoint = out/(k+'.pt')
        torch.save(m.state_dict(),checkpoint)
        saved[k] = digest(checkpoint)
    return models,dict(steps=i,seconds=seconds,weights=saved,history=history,
                       parameters=vector(models['Order']).numel(),raw=digest(path))


def reload(out,bank,training):
    assert training['raw'] == digest(out/'updates.npz')
    models = {}
    i = training['steps']
    with np.load(out/'updates.npz') as data:
        for k in ARMS:
            checkpoint = out/(k+'.pt')
            assert digest(checkpoint) == training['weights'][k]
            model = models[k] = fresh()
            model.load_state_dict(torch.load(checkpoint,weights_only=True,map_location='cpu'))
            keys = key_wire(model,bank['validation_Source'])
            center = key_wire(model,bank['text'])
            assert np.array_equal(keys,data[f'{k}_keys_{i}'])
            assert np.array_equal(center,data[f'{k}_text_{i}'])
            assert world.calibration(keys,center,bank['validation_'+k]) == training['history'][k][str(i)]
    return models


def collect(model,frozen,archive,calibration,reference):
    """Produce keys before consulting any future target. Reopen the original detail by address."""
    key = key_wire(model,archive)
    text = key_wire(model,calibration)
    raw = world.raw_fields(key,text)
    decoded,checks = exchange(frozen,raw,archive,reference)
    assert checks['addresses_changed'] == checks['output_changed_on_key_swap']
    assert checks['output_changed_on_detail_swap'] == checks['queries']
    z,next_ids = probe.read(frozen,key)
    np.testing.assert_array_equal(z,world.values(key))
    return dict(keys=key,text=text,forecast=next_ids.reshape(-1,4,2,8),**decoded),checks


def passed(arm,paired):
    change = paired['opposite_order']
    return bool(probe.passed(arm) and change['estimate'] >= .10 and change['ci95'][0]>0)


def evaluate(out,models,training,frozen,bank,panel,targets,replay):
    data = dict(training=training,setup=digest(out/'setup.json'),decision='inconclusive')
    # Replay greedy predictions on validation even if the learning control stops early.
    data['validation_decodes'] = {}
    with np.load(out/'updates.npz') as snapshots:
        for name in ARMS:
            keys = snapshots[f"{name}_keys_{training['steps']}"]
            _,decoded = probe.read(frozen,keys)
            data['validation_decodes'][name] = sha(decoded)
    if training['steps'] == 500:
        assert training['history']['Order']['500']['same_order'] < .80
        return data
    assert training['steps'] == 2000 and training['history']['Order']['500']['same_order'] >= .80
    data.update(arms={},raw={},forecast={},diagnostics={},interventions={},shortcuts={},
                storage=dict(key_bytes=1024,detail_bytes=1024),paired_vs_frozen={})
    baseline = prior.balance(world.raw_fields(bank['report_Source'],bank['text']))
    rows = {}
    for name,model in models.items():
        path = out/(name+'.npz')
        record,checks = collect(model,frozen,bank['report_Source'],bank['text'],
                                bank['report_Source_read'])
        if replay:
            with np.load(path) as prior_raw:
                assert set(record) == set(prior_raw)
                for field,arr in record.items():
                    np.testing.assert_array_equal(arr,prior_raw[field])
        else:
            assert not path.exists()
            np.savez(path,**record)
        data['raw'][name] = digest(path)
        raw = rows[name] = world.raw_fields(record['keys'],record['text'])
        data['arms'][name] = events.score(panel,raw['vectors'],bank['report_Source_read'],center=raw['center'])
        delta = prior.balance(raw)-baseline
        data['paired_vs_frozen'][name] = dict(zip(events.STRATA,events._confidence(panel,delta,5000,260),strict=True))
        data['forecast'][name] = {k:world.recovery(record['forecast'],targets[k]) for k in ARMS}
        data['interventions'][name] = checks
        data['shortcuts'][name] = world.shortcuts(panel,raw)
        z = world.directions(raw)
        _,votes = world.addresses(z,z)
        flat = world.values(record['keys'])
        n = len(np.unique(record['keys'],axis=0))
        data['diagnostics'][name] = dict(rank=audit259._rank(flat.reshape(len(flat),512)),
            slots=[audit259._rank(flat[:,j]) for j in (0,1)],unique=n,duplicates=len(flat)-n,
            directional=world.grouped_hits(votes))
        print(name,data['arms'][name]['centered'],data['forecast'][name],data['shortcuts'][name])
    change = prior.balance(rows['Consequence'])-prior.balance(rows['Order'])
    data['paired'] = dict(zip(events.STRATA,events._confidence(panel,change,5000,260),strict=True))
    primary = passed(data['arms']['Consequence'],data['paired'])
    data['decision'] = 'success' if primary else 'negative'
    data['all_roles'] = primary and all(x['half_credit']>.60 for x in data['shortcuts']['Consequence'].values())
    return data


def main(mode,out,f257,f259,f260,cache):
    torch.set_float32_matmul_precision('highest')
    setup,report,splits = bindings(f257,f259,f260,cache)
    frozen = probe.frozen(f259,'Vector').requires_grad_(False)
    setup['frozen_state'] = frozen_hash(frozen)
    out.mkdir(exist_ok=True,parents=True)
    if mode == 'preflight':
        bank = freeze(frozen,f257,f260,splits,report)
        return preflight(out,setup,frozen,bank,splits)
    assert mode in ('run','verify')
    original = load(out/'setup.json')
    assert all(original[k] == v for k,v in setup.items())
    assert original['frozen'] == digest(out/'frozen.npz')
    with np.load(out/'frozen.npz') as saved:
        bank = dict(saved)
    replay = mode == 'verify'
    if replay:
        check = freeze(frozen,f257,f260,splits,report)
        assert set(check) == set(bank)
        for key in bank:
            np.testing.assert_array_equal(check[key],bank[key])
        del check
        old = load(out/'scores.json')
        training = old['training']
        models = reload(out,bank,training)
    else:
        assert not list(out.glob('*.pt')) and not (out/'updates.npz').exists()
        models,training = train(out,bank['train_Source'],{k:bank['train_'+k] for k in ARMS},
                                bank['validation_Source'],{k:bank['validation_'+k] for k in ARMS},
                                bank['text'],setup['initial'])
    data = evaluate(out,models,training,frozen,bank,report,splits['report'],replay)
    assert setup['frozen_state'] == frozen_hash(frozen)
    if replay:
        assert data == old
        write(out/'agreement.json',dict(frozen=len(bank),validation=len(ARMS),
                                        report=len(data.get('arms',{})),errors=0))
        write(out/'verified.json',data)
    else:
        write(out/'scores.json',data)
    print(data['decision'],data.get('paired'))


if __name__ == '__main__':
    assert __debug__
    main(sys.argv[1],*map(Path,sys.argv[2:]))
