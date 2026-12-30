"""F296. Two matched F263 continuations with one independent change apiece."""
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel

import audit263
import integrity_panel as markers
import prevention_panel as test
import subword_integrity as reading
import subword_recursion as rec
from subword_codec import Codec
from subword_common import HERE,Step,bind,digest,fingerprint,load,observations,stream,vector,write
from subword_tree import Tree,objective

SPEC = HERE.parent/'tasks/00284-subword-prevention.json'
MODULES = [*reading.MODULES,'subword_recursion','subword_prevention','prevention_panel',
           'audit296','test_subword_prevention']


def inputs(f257,f259,f263,f292):
    setup = bind(f257,SPEC,MODULES)
    assert '4090' in setup['device']
    for key,path in (('f259',f259),('f263',f263),('f292',f292)):
        old,cfg = load(path/'verified.json'),load(path/'setup.json')
        assert old==load(path/'scores.json') and old['setup']==digest(path/'setup.json')
        for name in ('f257','f259','f263'):
            if name in setup:
                assert cfg[name]==setup[name]
        for name,h in cfg['code'].items():
            if name in setup['code']:
                assert setup['code'][name]==h
        if key=='f292':
            assert old['decision']=='success'
            for name,h in old['raw'].items():
                assert digest(path/(name+'.npz'))==h
        else:
            info = old['updates']['Mean']
            assert digest(path/'Mean.pt')==info['weights'] and digest(path/'Mean.npz')==info['raw']
            if key=='f263':
                assert cfg['device']==setup['device'] and info['steps']==test.STEPS
                assert digest(path/'Mean-updates.npz')==info['log']
        setup[key] = digest(path/'verified.json')
    train = stream(f257,'train')
    starts,rates = rec.schedule(len(train))
    with np.load(f263/'Mean-updates.npz') as archive:
        np.testing.assert_array_equal(archive['starts'],starts)
        np.testing.assert_array_equal(archive['rates'],rates)
    draws = test.injections()
    setup.update(starts=fingerprint(starts),rates=fingerprint(rates),
                 draws={k:fingerprint(x) for k,x in draws.items()})
    panel = markers.sources(f257)
    with np.load(f292/'panel.npz') as original:
        for k,x in panel.items():
            np.testing.assert_array_equal(x,original[k])
    return setup,train,starts,rates,draws,panel


def freeze_gradient(gradient):
    """Suppress both input and output gradients before global clipping."""
    return torch.cat([torch.zeros_like(gradient[:10000]),gradient[10000:]],dim=0)


def new_model(f259,arm):
    model = rec.fresh('Mean',f259)
    assert arm in test.FITS and all(x.grad is None for x in model.parameters())
    if arm=='Freeze':
        model.base.table.weight.register_hook(freeze_gradient)
    return model


def batch(rows,ix,arm,pos,labels):
    """Gather a private copy. The same IDs serve as both source and target."""
    x = rows[ix].long()
    if arm=='Uniform':
        x.scatter_(1,pos[:,None],labels[:,None])
    return x


def fresh_step(model,example):
    before = vector(model)
    assert all(x.grad is None for x in model.parameters())
    step = Step(model,example,objective)
    assert torch.equal(before,vector(model))
    assert step.opt.state and all(not v.any() for s in step.opt.state.values() for v in s.values())
    assert all(g['weight_decay']==0 for g in step.opt.param_groups
               if any(p is model.base.table.weight for p in g['params']))
    return step


def check_text(model,step,initial,arm,moved):
    x = model.base.table.weight
    assert torch.equal(initial,x[:10000])==(arm=='Freeze' or not moved)
    if arm=='Freeze':
        assert not x.grad[:10000].any()
        for key in ('exp_avg','exp_avg_sq'):
            assert not step.opt.state[x][key][:10000].any()
    else:
        assert x.grad[:10000].norm()>0


def check_gradients(f259,arm,x):
    # A disposable model. Neither its gradients nor its graph are handed to Adam.
    model = new_model(f259,arm)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        value = objective(model,x)[0]
    value.backward()
    for param in model.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()
        if param is not model.base.table.weight:
            assert param.grad.norm()>0
    assert model.levels.grad.norm(dim=1).min()>0
    rows = model.base.table.weight.grad[:10000]
    assert (rows.norm().item()==0)==(arm=='Freeze')
    return value.item()


def check_updates(f259,f263,arm,rows,starts,draws,val):
    examples = []
    for i in (0,1):
        ix,pos,ids = [torch.as_tensor(a[i],device='cuda') for a in (starts,draws['pos'],draws['ids'])]
        old = rows[ix].clone()
        x = batch(rows,ix,arm,pos,ids)
        assert torch.equal(rows[ix],old)
        expected = old.long()
        if arm=='Uniform':
            expected[torch.arange(len(x),device='cuda'),pos] = ids
            assert (x!=old).sum()>=30
        assert torch.equal(x,expected)
        examples.append(x)
    loss = check_gradients(f259,arm,examples[0])
    torch.cuda.synchronize()
    model = new_model(f259,arm)
    initial = vector(model)
    assert rec.evaluate(model,val)==load(f263/'verified.json')['updates']['Mean']['history']['0']
    original = model.base.table.weight[:10000].detach().clone()
    query = model.queries.detach().clone()
    step = fresh_step(model,examples[0])
    for x,rate in zip(examples,(0.,.00001),strict=True):
        y = step(x,torch.tensor(rate,device='cuda'))
        assert torch.isfinite(y).all() and y[1]>0
        assert torch.equal(initial,vector(model))==(rate==0.)
        assert torch.equal(model.queries,query)==(rate==0.)
        check_text(model,step,original,arm,rate>0)
        if rate==0.:
            np.testing.assert_allclose(y[0].item(),loss,rtol=1e-6,atol=1e-6)
            with np.load(f263/'Mean-updates.npz') as archive:
                first = archive['log'][0,0]
            if arm=='Freeze':
                np.testing.assert_allclose(first,loss,rtol=1e-6,atol=1e-6)
            else:
                assert first!=loss
    return dict(initial=fingerprint(initial.cpu().numpy()),loss=loss)


def train(out,arm,f259,rows,val,starts,rates,draws,expected):
    model = new_model(f259,arm)
    assert fingerprint(vector(model).cpu().numpy())==expected['initial']
    ix,lr,pos,ids = [torch.as_tensor(a,device='cuda') for a in (starts,rates,draws['pos'],draws['ids'])]
    def get(i):
        return batch(rows,ix[i],arm,pos[i],ids[i])
    initial = model.base.table.weight[:10000].detach().clone()
    step = fresh_step(model,get(0))
    log = torch.empty(len(rates),7,device='cuda')
    history = {}
    torch.cuda.synchronize()
    start = time.monotonic()
    for i in range(len(rates)+1):
        if i:
            log[i-1].copy_(step(get(i-1),lr[i-1]))
        if i==1:
            np.testing.assert_allclose(log[0,0].item(),expected['loss'],rtol=1e-6,atol=1e-6)
        if i and i%100==0:
            assert torch.isfinite(log[i-100:i]).all()
            if i==100 or i%1000==0:
                print(arm,i,'loss',log[i-100:i,0].mean().item(),'elapsed',time.monotonic()-start)
        if i in test.CHECKPOINTS:
            if i:
                check_text(model,step,initial,arm,True)
            score = history[str(i)] = rec.evaluate(model,val)
            print(arm,i,'clean',[round(x['acc'],5) for x in score],
                  'donor',[round(x['shuffle'],5) for x in score],time.monotonic()-start)
            if i==10000 and rec.should_stop(history):
                break
    elapsed = time.monotonic()-start
    trace = out/(arm+'-updates.npz')
    log = log[:i].cpu().numpy()
    with trace.open('xb') as f:
        np.savez(f,starts=starts[:i],rates=rates[:i],log=log)
    ckpt = out/(arm+'.pt')
    with ckpt.open('xb') as f:
        torch.save(model.state_dict(),f)
    return dict(steps=i,seconds=elapsed,history=history,log=digest(trace),weights=digest(ckpt),
                initial_loss=float(log[0,0]),last100=log[-100:].astype(float).mean(0).tolist())


def load_model(path,leaf=False):
    model = Codec('Mean') if leaf else Tree('Mean')
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return model.cuda().eval().requires_grad_(False)


def old_packets(leaf,p):
    rows = p['rows']
    padded = np.pad(rows,((0,-len(rows)%8),(0,0)),mode='edge')
    wire, = reading.packets(leaf,padded,0)
    padded.fill(0)
    return wire


def score(model,p,tag,legacy):
    depth = 0 if tag=='F259' else 3
    synthetic,probe = reading.trial(model,p['seeds'])
    natural,signatures = reading.natural(model,p,depth)
    previous = reading.open_packets(model,legacy,0).ravel()[p['offset']]
    if not depth:
        assert fingerprint(legacy)==signatures[0]
        np.testing.assert_array_equal(previous,natural['natural'][0])
    return dict(**synthetic,**natural,legacy=previous),dict(probe=probe,natural=signatures)


def report(model,ids,folder,name,replay):
    path = folder/(name+'.npz')
    wires = rec.messages(model,ids)
    if replay:
        with np.load(path) as f:
            saved = dict(f)
        for k,x in wires.items():
            np.testing.assert_array_equal(x,saved[k])
        raw = rec.read_only(model,{k:saved[k] for k in wires},ids,replay=True)
        for k,x in raw.items():
            if k!='loss':
                np.testing.assert_array_equal(x,saved[k])
        diff = float(np.max(np.abs(raw['loss']-saved['loss'])))
        assert diff<=1e-5
        return saved,diff
    raw = rec.read_only(model,wires,ids)
    with path.open('xb') as file:
        np.savez(file,**raw)
    return raw,None


def controls():
    ids = dict(base=980,correct=970,donor=670,n=1000)
    spans = dict(base=500,correct=400,n=1000)
    facts = dict(steps=30000,ref_lost=810,lost=162,natural=4978,
                 report={'64':dict(all=ids,spans=spans)})
    assert test.verdict(**facts)['decision']=='success'
    for key,change in [('completed',dict(steps=10000)),('losses',dict(lost=163)),
                       ('natural',dict(natural=4977))]:
        assert not test.verdict(**{**facts,**change})['checks'][key]
    for key,obj,col in [('donor',ids,'donor'),('tokens',ids,'base'),('exact',spans,'base')]:
        obj[col] += 1
        assert not test.verdict(**facts)['checks'][key]
        obj[col] -= 1


def preflight(out,f257,f259,f263,f292,setup,train_ids,starts,draws,p):
    out.mkdir(parents=True,exist_ok=True)
    rec.oracle()
    controls()
    reading.controls(p)
    val = rec.panel(f257,'validation')
    probe = rec.fresh('Mean',f259)
    assert rec.check_wire(probe,val,f259)>.98
    del probe
    rows = torch.tensor(np.asarray(train_ids),device='cuda',dtype=torch.int32).unfold(0,64,1)
    updates = {k:check_updates(f259,f263,k,rows,starts,draws,val) for k in test.FITS}
    assert updates['Uniform']['initial']==updates['Freeze']['initial']
    del rows
    root = load_model(f263/'Mean.pt')
    old = load_model(f259/'Mean.pt',True)
    _,diff = report(root,rec.panel(f257,'report'),f263,'Mean',True)
    legacy = old_packets(old,p)
    banks = {'F259':score(old,p,'F259',legacy)[0],'Reference':score(root,p,'Reference',legacy)[0]}
    checks = test.cross(p,banks,f292)
    print('Cross-card',checks,'archive error',diff,'updates',updates)
    setup.update(archive_error=diff,updates=updates,card=checks,legacy=fingerprint(legacy))
    counts = dict(sources=4,schedule=30000,altered=960000,initial=2,wire=4,report=2048,card=2,
                  updates=4,markers=320000,counts=5281,decision=6)
    setup['observations'] = observations(SPEC,{k:(0,n) for k,n in counts.items()})
    write(out/'setup.json',setup)


def evaluate(out,f257,f259,f263,f292,p,verify,prior,training):
    banks,raw,streams,tables,hashes,errors = {},{},{},{},{},{}
    old = load_model(f259/'Mean.pt',True)
    legacy = old_packets(old,p)
    assert fingerprint(legacy)==prior['legacy']
    ids = rec.panel(f257,'report')
    files = dict(F259=f259/'Mean.pt',Reference=f263/'Mean.pt',
                 Uniform=out/'Uniform.pt',Freeze=out/'Freeze.pt')
    for name in test.READERS:
        if name in training:
            assert digest(files[name])==training[name]['weights']
        model = old if name=='F259' else load_model(files[name])
        banks[name],streams[name] = score(model,p,name,legacy)
        hashes[name] = reading.store(out,name+'-markers',banks[name],verify)
        tables[name] = model.base.table.weight[:10000].cpu().numpy()
        if name=='Reference':
            raw[name],errors[name] = report(model,ids,f263,'Mean',True)
        elif name in training:
            raw[name],errors[name] = report(model,ids,out,name,verify)
            h = digest(out/(name+'.npz'))
            if verify:
                assert h==training[name]['raw']
            else:
                training[name]['raw'] = h
        print(name,'markers and report checked')
    assert test.cross(p,banks,f292)==prior['card'] and fingerprint(legacy)==prior['legacy']
    measures,damage = {},{}
    for name,bank in banks.items():
        summary = measures[name] = dict(markers=markers.overview(p,bank),legacy=test.legacy(p,bank))
        if name!='F259':
            summary['report'] = audit263.measure(raw[name])
            summary['tokens'] = test.report_groups(p,raw['Reference'],raw[name])
            damage[name] = markers.paired(p,banks['F259'],bank,tables['F259'],tables[name])
    assert damage['Reference']['primary']['lost']==prior['card']['losses']
    assert measures['Reference']['report']==load(f263/'verified.json')['arms']['Mean']
    decisions = {}
    for name in test.FITS:
        measures[name]['change'] = test.changes(damage['Reference'],damage[name])
        n = measures[name]['markers']['primary']['natural'][0]['correct']
        decisions[name] = test.verdict(training[name]['steps'],prior['card']['losses'],
                                       damage[name]['primary']['lost'],n,measures[name]['tokens'])
        print(name,damage[name]['primary']['lost'],n,decisions[name])
    result = dict(arms=measures,damage=damage,streams=streams,markers=hashes,judgments=decisions,
                  examples=test.examples(f257,p,banks,raw),decision=decisions['Uniform']['decision'])
    return result,errors


def main(mode,out,f257,f259,f263,f292):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    meta,train_ids,starts,rates,draws,p = inputs(f257,f259,f263,f292)
    if mode=='preflight':
        return preflight(out,f257,f259,f263,f292,meta,train_ids,starts,draws,p)
    prior = load(out/'setup.json')
    assert meta=={k:v for k,v in prior.items() if k not in ('card','archive_error','observations','legacy','updates')}
    verify = mode=='verify'
    if verify:
        previous = load(out/'scores.json')
        training = previous['updates']
        for k in test.FITS:
            assert digest(out/(k+'-updates.npz'))==training[k]['log']
    else:
        assert not list(out.glob('*.pt')) and not list(out.glob('*.npz'))
        rows = torch.tensor(np.asarray(train_ids),device='cuda',dtype=torch.int32).unfold(0,64,1)
        val = rec.panel(f257,'validation')
        training = {}
        for k in test.FITS:
            training[k] = train(out,k,f259,rows,val,starts,rates,draws,prior['updates'][k])
            assert training[k]['history']['0']==load(f263/'verified.json')['updates']['Mean']['history']['0']
        del rows
    files = dict(draws=reading.store(out,'draws',draws,verify))
    exposure = {}
    for name in test.FITS:
        counts = test.exposure(train_ids,starts,draws,training[name]['steps'],name=='Uniform')
        files[name] = reading.store(out,name+'-exposure',counts,verify)
        exposure[name] = test.summary_exposure(counts,p,name=='Uniform')
    result,errors = evaluate(out,f257,f259,f263,f292,p,verify,prior,training)
    result.update(setup=digest(out/'setup.json'),updates=training,files=files,exposure=exposure)
    if verify:
        assert result==previous
        write(out/'agreement.json',errors)
        write(out/'verified.json',result)
    else:
        write(out/'scores.json',result)
    print(result['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==7
    main(sys.argv[1],*map(Path,sys.argv[2:]))
