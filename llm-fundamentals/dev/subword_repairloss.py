"""F393. Measure text recovery and hidden recovery with matched F387 Side heads."""
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend

import bitdepth_wire as wire
import repairloss_terms as terms
import sidecue_repair as head
import subword_bitdepth as deep
import subword_sidecue as side
import subword_traverse as prior
import traverse_path as path
from subword_common import HERE,Step,bind,digest,fingerprint,load,observations,vector,write
from subword_consequence import frozen_hash
from subword_open import store


SPEC = HERE.parent/'tasks/00381-subword-repairloss.json'
MODULES = [*side.MODULES,'repairloss_terms','subword_repairloss','test_subword_repairloss','audit393']
eq = np.testing.assert_array_equal


def inputs(f257,f348,f357,f381,f387):
    prev,tree,router,pilot,ids,draws = side.inputs(f257,f348,f357,f381)
    cfg = load(f387/'setup.json')
    history = load(f387/'verified.json')
    assert history==load(f387/'scores.json') and history['setup']==digest(f387/'setup.json')
    assert history['decision'] in ('success','negative')
    for key in prev:
        assert prev[key]==cfg[key]
    state = history['training']['Side']
    assert state['steps']==head.STEPS and state['reason']=='complete'
    for key,filename in [('weights','Side.pt'),('log','Side-steps.npz')]:
        assert digest(f387/filename)==state[key]
    assert digest(f387/'results.npz')==history['readout'] and digest(f387/'inputs.npz')==history['proof']
    blend = head.Repair('Side',(torch.zeros(4,512),torch.zeros(4,512)))
    blend.load_state_dict(torch.load(f387/'Side.pt',map_location='cpu',weights_only=True))
    blend = blend.eval().requires_grad_(False).cuda()
    prev.update(bind(f257,SPEC,MODULES))
    prev.update(f387=digest(f387/'verified.json'),blend=frozen_hash(blend),archive=history['training']['archive'],
                initial=state['initial'])
    partner = terms.donor(head.ITEMS)
    indices = np.arange(head.ITEMS)
    eq(partner[partner],indices)
    assert np.all(partner%8==indices%8) and np.all(partner//8!=indices//8)
    prev.update(donors=fingerprint(partner))
    return prev,tree,router,blend,pilot,ids,draws


def frozen(cfg,tree,router,blend):
    side.check_frozen(cfg,tree,router)
    assert frozen_hash(blend)==cfg['blend']


def check_step(tree,moments,mode,values,initial):
    model = head.fresh('Side',moments)
    original = vector(model)
    obj = head.objective(tree) if mode=='original' else terms.objective(tree,mode)
    step = Step(model,values,obj)
    assert fingerprint(original.cpu().numpy())==initial and torch.equal(vector(model),original)
    result = step(values,torch.tensor(1e-5,device='cuda')).clone()
    after = vector(model)
    assert torch.isfinite(result).all() and result[1]>0 and not torch.equal(after,original)
    return after,result


def validate_losses(cache,answers,tree,initial):
    n = len(cache)
    markers = torch.arange(n,device='cuda')
    donor = terms.batch(cache,answers,markers,'Wrong')
    x,bad,ids = head.source(donor)
    assert torch.equal(x,cache[:,:4].float()) and torch.equal(ids,answers)
    assert torch.equal(bad.flatten(1),cache[:,4].float().roll(n//2,0))
    assert not torch.equal(bad.flatten(1),cache[:,4].float())
    stats = head.stats(cache)
    values = terms.batch(cache,answers,markers[:head.BATCH],'Blend')
    base,labels,tokens = head.source(values)
    with torch.no_grad(),sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        net = head.fresh('Side',stats)
        h = net(base)
        scores = tree.read(h).float().flatten(0,1)
    y = scores[torch.arange(len(scores),device='cuda'),tokens.ravel()]
    ce = (scores.logsumexp(1)-y).mean()
    latent = 1-((h*labels).sum(-1)/(h.norm(dim=-1)*labels.norm(dim=-1))).mean()
    prior_update,prior_values = check_step(tree,stats,'original',values,initial)
    checks = {}
    for mode in terms.MODES:
        packed = terms.batch(cache,answers,markers[:head.BATCH],mode)
        changed,metrics = check_step(tree,stats,mode,packed,initial)
        target = head.source(packed)[1]
        term = 1-((h*target).sum(-1)/(h.norm(dim=-1)*target.norm(dim=-1))).mean()
        torch.testing.assert_close(metrics[2],ce)
        torch.testing.assert_close(metrics[3],term)
        expected = {'Text':ce,'Latent':latent,'Blend':ce+.5*latent,'Wrong':ce+.5*term}[mode]
        torch.testing.assert_close(metrics[0],expected)
        if mode=='Blend':
            reference = prior_update
            torch.testing.assert_close(metrics,prior_values)
        elif mode=='Wrong':
            reference = None
            assert not torch.equal(changed,prior_update)
        else:
            altered = packed.clone()
            cols = slice(4*512,5*512) if mode=='Text' else slice(5*512,None)
            altered[:,cols] = packed[:,cols].roll(1,0)
            assert not torch.equal(altered,packed)
            assert torch.equal(head.source(altered)[0],base)
            reference,alt = check_step(tree,stats,mode,altered,initial)
            torch.testing.assert_close(metrics[0],alt[0])
        error = None
        if reference is not None:
            error = float((reference-changed).abs().max())
            assert error<1e-6
        checks[mode] = dict(loss=metrics[0].item(),grad=metrics[1].item(),max_change=error)
        print('Objective',mode,checks[mode],flush=True)
    return checks


def qualify(out,cfg,tree,router,blend,pilot,f381,f387):
    q,a = prior.split(pilot)
    archive = head.prepare(tree,pilot)
    loc,live,direct,opened,known = side.check_reads(tree,router,wire.pack(deep.encode(tree,pilot),3),q)
    assert torch.equal(archive[:,:4],direct)
    with np.load(f381/'Three-steps.npz') as z:
        eq(loc,z['16384'])
    endpoint = head.answer(tree,blend,direct)
    with np.load(f387/'Side-steps.npz') as z:
        eq(z['0'],known)
        eq(z['16384'],endpoint)
    correct = (endpoint==a).all(2)
    assert int(correct.sum())==597 and (known==a).all(2).sum()==511
    reply = head.answer(tree,blend,live)
    mask = loc==prior.SLOTS
    eq(reply[mask],endpoint[mask])
    targets = torch.as_tensor(a.reshape(-1,8).astype('i8'),device='cuda')
    checks = validate_losses(archive,targets,tree,cfg['initial'])
    gram = terms.diagnostics(blend,direct,archive[:,4])
    score = terms.alignment(gram)
    assert score['answer']>score['sibling']
    test = a[:1].copy()
    test[0,0,7] = (int(test[0,0,7])+1)%10000
    counts,_ = terms.score(prior.SLOTS[None],test,a[:1],a[:1])
    assert counts==dict(found=8,joint=7,ids=63,exact=7,gained=0,lost=1,joint_gain=0,joint_loss=1)
    frozen(cfg,tree,router,blend)
    sizes = dict(verified=5,schedule=head.STEPS,donors=head.ITEMS,original=511,blend=597,
                 gradients=4,targets=len(archive),path=loc.size,cosine=loc.size,bad=8)
    cfg.update(checks=checks,pilot=score,observations=observations(SPEC,{k:(0,v) for k,v in sizes.items()}))
    write(out/'setup.json',cfg)


def fit(out,tree,label,setup,features,answers,moments,order,rates,validation,a,until):
    net = head.fresh('Side',moments)
    initial = setup['initial']
    assert fingerprint(vector(net).cpu().numpy())==initial
    lr = torch.as_tensor(rates,device='cuda')
    batch = head.combine(features[:head.BATCH],answers[:head.BATCH])
    step = Step(net,batch,terms.objective(tree,label))
    assert fingerprint(vector(net).cpu().numpy())==initial
    trace = torch.empty((head.STEPS,5),device='cuda')
    saved,history = {},{}
    reason = 'complete'
    torch.cuda.synchronize()
    start = time.monotonic()
    for i in range(head.STEPS+1):
        if i:
            idx = order[i-1]
            batch = terms.batch(features,answers,idx,label)
            trace[i-1].copy_(step(batch,lr[i-1]))
        if i%100==0 or i==head.STEPS:
            assert torch.isfinite(trace[max(i-100,0):i]).all()
            now = time.monotonic()
            if i<head.STEPS and (now-start>=800 or now>=until):
                reason = 'timeout'
            if i and i%1000==0:
                print(label,i,round(now-start,2),trace[i-100:i].mean(0).tolist(),flush=True)
        if i in head.CHECKS or reason!='complete':
            saved[str(i)] = head.answer(tree,net,validation)
            history[str(i)] = side.count(saved[str(i)],a)
            if i==0:
                assert history['0']['exact']==511
            print(label,'validation',i,history[str(i)],flush=True)
            if terms.stop(history,i):
                reason = 'pilot dropped over twenty points'
            if reason!='complete':
                break
    elapsed = time.monotonic()-start
    weights = out/(label+'.pt')
    tracefile = out/(label+'-steps.npz')
    with weights.open('xb') as f:
        torch.save(net.state_dict(),f)
    with tracefile.open('xb') as f:
        np.savez(f,trace=trace[:i].cpu().numpy(),rates=rates[:i],**saved)
    return dict(initial=initial,steps=i,reason=reason,seconds=elapsed,weights=digest(weights),
                log=digest(tracefile),history=history,bytes=weights.stat().st_size)


def train(out,setup,tree,blend,pilot,draws,verify):
    rows,order,rates = draws
    q,a = prior.split(pilot)
    validation = head.addressed(tree,wire.pack(deep.encode(tree,pilot),3),q)
    start = time.monotonic()
    features,checksum = side.prepare(tree,rows)
    assert checksum==setup['archive']
    moments = head.stats(features)
    for k,v in zip(('center','scale'),moments,strict=True):
        assert torch.equal(getattr(blend,k),v)
    answers = torch.as_tensor(prior.split(rows)[1].reshape(-1,8).astype('i8'),device='cuda')
    eq(answers.cpu().numpy(),rows.reshape(-1,16)[:,8:])
    order = torch.as_tensor(order,device='cuda')
    torch.cuda.synchronize()
    elapsed = time.monotonic()-start
    print('Feature digest',checksum,elapsed,'s',flush=True)
    result = load(out/'scores.json')['training'] if verify else dict(archive=checksum,seconds=elapsed)
    assert checksum==result['archive']
    models = {}
    for label in terms.TRAIN:
        if not verify:
            result[label] = fit(out,tree,label,setup,features,answers,moments,order,rates,validation,a,start+3000)
        item = result[label]
        weights = out/(label+'.pt')
        log = out/(label+'-steps.npz')
        assert digest(weights)==item['weights'] and digest(log)==item['log']
        net = head.fresh('Side',moments)
        assert fingerprint(vector(net).cpu().numpy())==item['initial']
        state = torch.load(weights,map_location='cpu',weights_only=True)
        assert torch.equal(state['center'],net.center.cpu()) and torch.equal(state['scale'],net.scale.cpu())
        net.load_state_dict(state)
        net.eval().requires_grad_(False)
        with np.load(log) as z:
            eq(head.answer(tree,net,validation),z[str(item['steps'])])
        models[label] = net
    return result,models


@torch.no_grad()
def evaluate(out,f387,tree,router,blend,ids,models,training,verify):
    q,a = prior.split(ids)
    packet = wire.pack(deep.encode(tree,ids),3)
    reads = [side.check_reads(tree,router,packet[i:i+512],q[i:i+512]) for i in range(0,len(ids),512)]
    loc,live,known,opened,all_words = [
        (torch.cat(part) if torch.is_tensor(part[0]) else np.concatenate(part)) for part in zip(*reads,strict=True)]
    with np.load(f387/'inputs.npz') as z:
        eq(z['SideRouted'],head.signatures(live))
        eq(z['SideDirect'],head.signatures(known))
    answers = dict(Unchanged=opened,UnchangedDirect=all_words)
    for mode,net in dict(Blend=blend,**models).items():
        answers[mode] = head.answer(tree,net,live)
        answers[mode+'Direct'] = head.answer(tree,net,known)
    with np.load(f387/'results.npz') as z:
        eq(loc,z['address'])
        for k in ('Unchanged','UnchangedDirect','Side','SideDirect'):
            eq(answers[k.replace('Side','Blend')],z[k])
    rows,deltas = {},{}
    for k,pred in answers.items():
        direct = k.endswith('Direct')
        location = np.broadcast_to(prior.SLOTS,loc.shape) if direct else loc
        if not direct:
            mask = loc==prior.SLOTS
            eq(pred[mask],answers[k+'Direct'][mask])
        rows[k],deltas[k] = terms.score(location,pred,a,all_words if direct else opened)
        print(k,rows[k],flush=True)
    # The label embedding is computed only after decoding for the diagnostic.
    target = path.queries(tree,a).reshape(-1,512)
    measurements,alignment = {},{}
    for k,net in dict(Unchanged=None,Blend=blend,**models).items():
        measurements[k] = terms.diagnostics(net,known,target)
        alignment[k] = terms.alignment(measurements[k])
        print(k,'alignment',alignment[k],flush=True)
    raw = store(out,'results',dict(address=loc,**answers),verify)
    detail = store(out,'geometry',measurements,verify)
    return dict(rows=rows,readout=raw,geometry=detail,alignment=alignment,**terms.compare(deltas,training))


def run(mode,out,*folders):
    torch.set_float32_matmul_precision('highest')
    f381,f387 = folders[-2:]
    cfg,tree,router,blend,pilot,ids,draws = inputs(*folders)
    if mode=='preflight':
        out.mkdir(parents=True,exist_ok=True)
        return qualify(out,cfg,tree,router,blend,pilot,f381,f387)
    setup = load(out/'setup.json')
    assert setup.keys()==cfg.keys()|{'checks','observations','pilot'}
    assert all(v==setup[k] for k,v in cfg.items())
    verify = mode=='verify'
    if not verify:
        assert {p.name for p in out.iterdir()}=={'setup.json'}
    training,models = train(out,setup,tree,blend,pilot,draws,verify)
    frozen(setup,tree,router,blend)
    metrics = evaluate(out,f387,tree,router,blend,ids,models,training,verify)
    frozen(setup,tree,router,blend)
    result = dict(setup=digest(out/'setup.json'),training=training,**metrics)
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print('F393',result['decision'],result['paired'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==8 and sys.argv[1] in ('preflight','run','verify')
    run(sys.argv[1],*map(Path,sys.argv[2:]))
