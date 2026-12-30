"""F387. Does a known quote repair its recovered neighbor after the F381 decision?"""
from hashlib import sha256
from pathlib import Path
import sys
import time

import numpy as np
import torch

import audit357
import bitdepth_wire as wire
import sidecue_repair as head
import subword_bitdepth as deep
import subword_traverse as prior
import traverse_path as path
from subword_common import HERE,Step,bind,digest,fingerprint,load,observations,vector,write
from subword_consequence import frozen_hash
from subword_open import store


SPEC = HERE.parent/'tasks/00375-subword-sidecue.json'
MODULES = [*prior.MODULES,'audit381_paths','sidecue_repair','subword_sidecue','test_subword_sidecue','audit387']
LABELS = ('Side','Self')
eq = np.testing.assert_array_equal


def inputs(f257,f348,f357,f381):
    old,pilot,ids,_,draws = prior.inputs(f257,f348,f357)
    check = load(f381/'setup.json')
    summary = load(f381/'verified.json')
    assert summary==load(f381/'scores.json') and summary['setup']==digest(f381/'setup.json')
    assert summary['decision']=='success' and all(summary['checks'].values())
    for name,v in old.items():
        assert check[name]==v
    for name,h in summary['raw'].items():
        assert digest(f381/name)==h
    state = summary['training']['Three']
    assert digest(f381/'Three.pt')==state['weights'] and digest(f381/'Three-steps.npz')==state['log']
    assert state['reason']=='complete' and state['steps']==16384
    cfg = bind(f257,SPEC,MODULES)
    cfg.update(f381=digest(f381/'verified.json'),f348=old['f348'],f357=old['f357'],draws=old['draws'])
    tree = prior.writer(f357,'Three')
    router = path.Router((torch.zeros(4,512),torch.zeros(4,512)))
    router.load_state_dict(torch.load(f381/'Three.pt',map_location='cpu',weights_only=True))
    router = router.eval().cuda().requires_grad_(False)
    cfg.update(frozen=frozen_hash(tree),router=frozen_hash(router),writer_bytes=(f357/'Three.pt').stat().st_size,
               router_bytes=(f381/'Three.pt').stat().st_size)
    assert cfg['frozen']==check['qualification']['Three']['frozen']
    order,rates = head.schedule()
    assert order.shape==(head.STEPS,head.BATCH) and rates.shape==(head.STEPS,)
    for sequence in order.reshape(4,-1):
        eq(np.sort(sequence),np.arange(head.ITEMS))
    cfg.update(order=fingerprint(order),rates=fingerprint(rates))
    return cfg,tree,router,pilot,ids,(draws[0],order,rates)


def check_frozen(cfg,tree,router):
    assert frozen_hash(tree)==cfg['frozen'] and frozen_hash(router)==cfg['router']


def select(oracle,loc):
    idx = torch.arange(len(loc),device=loc.device)[:,None]*8+loc
    content = oracle[idx.flatten(),:3]
    return torch.cat([content,oracle[:,3:]],1)


@torch.no_grad()
def check_reads(tree,router,packet,cue):
    loc,live = head.descend(tree,router,packet,cue)
    oracle = head.addressed(tree,packet,cue)
    assert torch.equal(select(oracle,loc),live)
    known = head.answer(tree,None,oracle)
    opened = head.answer(tree,None,live)
    eq(prior.read(known,loc.cpu().numpy()),opened)
    return loc.cpu().numpy().astype('u1'),live,oracle,opened,known


def count(answer,target):
    correct = answer==target
    return dict(acc=float(correct.mean()),exact=int(correct.all(-1).sum()))


def cue_swaps(q,x,wrong):
    # Different stories can supply the same quote. Check both directions and keep all rows.
    equal = (q==np.roll(q,len(q)//2,0)).all(-1)
    changed = (head.channels(x,'Side')!=head.channels(wrong,'Side')).flatten(1).any(1)
    eq(changed.cpu().numpy(),~equal.ravel())
    assert not equal.all()
    return int(equal.sum())


def qualify(out,cfg,tree,router,pilot,f381):
    q,a = prior.split(pilot)
    root = deep.encode(tree,pilot)
    packet = wire.pack(root,3)
    eq(audit357.reference(root.cpu().numpy().astype('f2'),3),packet)
    loc,live,x,opened,known = check_reads(tree,router,packet,q)
    original = path.live(tree,router,packet,q,1)
    eq(loc,original[0].cpu().numpy())
    eq(opened,original[1].cpu().numpy())
    with np.load(f381/'Three-steps.npz') as z:
        eq(loc,z['16384'])
    eq(known,prior.split(prior.decode(tree,packet))[1])
    score = count(known,a)
    assert score['exact']==511 and np.mean(loc==prior.SLOTS)>.97
    assert score['acc']==load(f381/'setup.json')['qualification']['Three']['acc']
    wrong = head.donor(x,False)
    different = head.donor(x,True)
    assert torch.equal(head.addressed(tree,packet,np.roll(q,len(q)//2,0)),wrong)
    assert torch.equal(head.addressed(tree,np.roll(packet,len(q)//2,0),q),different)
    assert torch.equal(head.channels(x,'Self'),head.channels(wrong,'Self'))
    ties = cue_swaps(q,x,wrong)
    training = head.prepare(tree,pilot)
    assert torch.equal(training[:,:4],x)
    answers = torch.as_tensor(a.reshape(-1,8).astype('i8'),device='cuda')
    batch = head.combine(training[:head.BATCH],answers[:head.BATCH])
    source,teacher,ids = head.source(batch)
    assert torch.equal(ids,answers[:head.BATCH]) and not teacher.requires_grad
    assert torch.equal(source,x[:head.BATCH].float())
    changed = batch.clone()
    changed[:,4*512:] = changed[:,4*512:].roll(1,0)
    assert torch.equal(head.source(changed)[0],source)
    moments = head.stats(training)
    checks = {}
    for label in LABELS:
        net = head.fresh(label,moments)
        initial = vector(net)
        eq(head.answer(tree,net,x),known)
        eq(head.answer(tree,net,live),opened)
        step = Step(net,batch,head.objective(tree))
        assert torch.equal(initial,vector(net))
        zero = step(batch,torch.tensor(0.,device='cuda')).clone()
        assert torch.equal(initial,vector(net))
        one = step(batch,torch.tensor(1e-5,device='cuda')).clone()
        assert torch.isfinite(one).all() and one[1]>0 and not torch.equal(initial,vector(net))
        torch.testing.assert_close(one[[0,2,3,4]],zero[[0,2,3,4]],rtol=0,atol=0)
        torch.testing.assert_close(one[0],one[2]+.5*one[3])
        if label=='Self':
            eq(head.answer(tree,net,x),head.answer(tree,net,wrong))
        assert torch.equal(net(head.source(changed)[0]),net(source))
        checks[label] = dict(initial=fingerprint(initial.cpu().numpy()),parameters=len(initial),
                             gradient=one[1].item(),text=one[2].item(),latent=one[3].item())
        print('Qualification',label,checks[label],flush=True)
    assert checks['Side']['initial']==checks['Self']['initial']
    check_frozen(cfg,tree,router)
    trial = {'0':dict(acc=.75),'2000':dict(acc=.65),'4000':dict(acc=.68)}
    assert head.stop(trial,4000)
    trial['4000']['acc'] = .7
    assert not head.stop(trial,4000)
    sizes = dict(sources=4,starts=path.TRAIN,schedule=head.STEPS,stories=8704,location=loc.size,
                 oracle=score['exact'],grad=2,donor=loc.size,wire=len(packet),path=loc.size,identity=2,decision=2)
    cfg.update(checks=checks,pilot=dict(duplicate_donors=ties,loc=fingerprint(loc),direct=score,routed=count(opened,a)),
               observations=observations(SPEC,{k:(0,v) for k,v in sizes.items()}))
    write(out/'setup.json',cfg)


def prepare(tree,rows):
    cache = torch.empty((8*len(rows),5,512),device='cuda',dtype=torch.half)
    codes = sha256()
    for start in range(0,len(rows),2048):
        reads = head.prepare(tree,rows[start:start+2048])
        assert torch.isfinite(reads).all() and not reads.requires_grad
        cache[8*start:8*start+len(reads)].copy_(reads)
        codes.update(reads.cpu().numpy())
        if (start+2048)%32768==0:
            print('Prepared',start+2048,'training records',flush=True)
    return cache,codes.hexdigest()


def fit(out,tree,label,setup,features,answers,moments,order,rates,validation,a,until):
    net = head.fresh(label,moments)
    initial = setup['checks'][label]['initial']
    assert fingerprint(vector(net).cpu().numpy())==initial
    lr = torch.as_tensor(rates,device='cuda')
    batch = head.combine(features[:head.BATCH],answers[:head.BATCH])
    step = Step(net,batch,head.objective(tree))
    assert fingerprint(vector(net).cpu().numpy())==initial
    trace = torch.empty((head.STEPS,5),device='cuda')
    saved,history = {},{}
    reason = 'complete'
    torch.cuda.synchronize()
    start = time.monotonic()
    for i in range(head.STEPS+1):
        if i:
            idx = order[i-1]
            batch = head.combine(features.index_select(0,idx),answers.index_select(0,idx))
            trace[i-1].copy_(step(batch,lr[i-1]))
        if i%100==0 or i==head.STEPS:
            assert torch.isfinite(trace[max(i-100,0):i]).all()
            now = time.monotonic()
            if i<head.STEPS and (now-start>=1200 or now>=until):
                reason = 'timeout'
            if i and i%1000==0:
                print(label,i,round(now-start,2),trace[i-100:i].mean(0).tolist(),flush=True)
        if i in head.CHECKS or reason!='complete':
            saved[str(i)] = head.answer(tree,net,validation)
            history[str(i)] = count(saved[str(i)],a)
            if i==0:
                assert history['0']==setup['pilot']['direct']
            print(label,'validation',i,history[str(i)],flush=True)
            if head.stop(history,i):
                reason = 'pilot dropped over five points'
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


def train(out,setup,tree,pilot,draws,verify):
    rows,order,rates = draws
    q,a = prior.split(pilot)
    validation = head.addressed(tree,wire.pack(deep.encode(tree,pilot),3),q)
    start = time.monotonic()
    features,checksum = prepare(tree,rows)
    moments = head.stats(features)
    answers = torch.as_tensor(prior.split(rows)[1].reshape(-1,8).astype('i8'),device='cuda')
    eq(answers.cpu().numpy(),rows.reshape(-1,16)[:,8:])
    order = torch.as_tensor(order,device='cuda')
    torch.cuda.synchronize()
    elapsed = time.monotonic()-start
    print('Feature digest',checksum,elapsed,'s',flush=True)
    result = load(out/'scores.json')['training'] if verify else dict(archive=checksum,seconds=elapsed)
    assert checksum==result['archive']
    models = {}
    for label in LABELS:
        if not verify:
            result[label] = fit(out,tree,label,setup,features,answers,moments,order,rates,validation,a,start+3200)
        item = result[label]
        weights = out/(label+'.pt')
        log = out/(label+'-steps.npz')
        assert digest(weights)==item['weights'] and digest(log)==item['log']
        net = head.fresh(label,moments)
        assert fingerprint(vector(net).cpu().numpy())==item['initial']
        state = torch.load(weights,map_location='cpu',weights_only=True)
        assert torch.equal(state['center'],net.center.cpu()) and torch.equal(state['scale'],net.scale.cpu())
        net.load_state_dict(state)
        net.eval().requires_grad_(False)
        with np.load(log) as z:
            eq(head.answer(tree,net,validation),z[str(item['steps'])])
        models[label] = net
    return result,models


def compare(values,training):
    contrast = np.stack((values['Side']['joint']-values['Self']['joint'],
                         values['Side']['joint']-values['Unchanged']['joint'],
                         values['Side']['ids']-values['Self']['ids'],
                         values['SideDirect']['exact']-values['DonorCue']['exact'],
                         values['SideDirect']['exact']-values['DonorRoot']['exact']),axis=-1)
    n = len(contrast)
    generator = np.random.default_rng(3871)
    bootstrap = np.concatenate([contrast[generator.integers(n,size=(100,n))].mean(1) for _ in range(50)])
    estimates = np.stack((contrast.mean(0),*np.quantile(bootstrap,[.025,.975],axis=0)),axis=1)
    names = ('joint_self','joint_original','ids_self','exact_wrong_cue','exact_wrong_root')
    intervals = dict(zip(names,estimates.tolist(),strict=True))
    checks = {k:v[1]>=.01 if k.startswith('joint') else v[1]>0 for k,v in intervals.items()}
    verdict = 'success' if all(checks.values()) else 'negative'
    if any(training[k]['reason']!='complete' for k in LABELS):
        verdict = 'inconclusive'
    return dict(decision=verdict,checks=checks,paired=intervals)


def by_row(loc,pred,truth,reference):
    correct = pred==truth
    exact = correct.all(-1)
    found = loc==prior.SLOTS
    joint = exact&found
    before = (reference==truth).all(-1)
    row = dict(found=int(found.sum()),joint=int(joint.sum()),ids=int(correct.sum()),exact=int(exact.sum()),
               gained=int((exact&~before).sum()),lost=int((~exact&before).sum()),
               joint_gain=int((joint&~before).sum()),joint_loss=int((~joint&before&found).sum()))
    cases = dict(joint=joint.mean(1),ids=correct.mean((1,2)),exact=exact.mean(1))
    return row,cases


@torch.no_grad()
def evaluate(out,f381,tree,router,ids,models,training,verify):
    old = load(f381/'scores.json')
    q,truth = prior.split(ids)
    packet = wire.pack(deep.encode(tree,ids),3)
    assert packet.tobytes()==(f381/'Three.bin').read_bytes()
    # Each sparse read only receives a stored root and one quote.
    runs = []
    for i in range(0,len(ids),512):
        runs.append(check_reads(tree,router,packet[i:i+512],q[i:i+512]))
    loc,live,known,base,direct = [
        (torch.cat(part) if torch.is_tensor(part[0]) else np.concatenate(part)) for part in zip(*runs,strict=True)]
    with np.load(f381/'Three.npz') as z:
        eq(z['address1'],loc)
        eq(z['answer1'],base)
    with np.load(f381/'Three-audit.npz') as z:
        eq(prior.split(z['pred'])[1],direct)
    print('Verified location and answers against F381',flush=True)
    inputs = dict(routed=head.signatures(live),direct=head.signatures(known))
    answers = dict(Unchanged=base,UnchangedDirect=direct)
    for label,net in models.items():
        answers[label] = head.answer(tree,net,live)
        answers[label+'Direct'] = head.answer(tree,net,known)
        inputs[label+'Routed'] = head.signatures(head.channels(live,label))
        inputs[label+'Direct'] = head.signatures(head.channels(known,label))
        match = loc==prior.SLOTS
        eq(answers[label][match],answers[label+'Direct'][match])
    eq(answers['Self'],prior.read(answers['SelfDirect'],loc))
    for mode,take_root in (('DonorRoot',True),('DonorCue',False)):
        x = head.donor(known,take_root)
        if mode=='DonorCue':
            ties = cue_swaps(q,known,x)
        answers[mode] = head.answer(tree,models['Side'],x)
        inputs[mode] = head.signatures(head.channels(x,'Side'))
    rows,metric = {},{}
    for key,pred in answers.items():
        addressed = key.endswith('Direct') or key.startswith('Donor')
        location = np.broadcast_to(prior.SLOTS,loc.shape) if addressed else loc
        reference = direct if addressed else base
        rows[key],metric[key] = by_row(location,pred,truth,reference)
        print(key,rows[key],flush=True)
    raw = store(out,'results',dict(address=loc,**answers),verify)
    proof = store(out,'inputs',inputs,verify)
    text = {k:old['rows'][k] for k in ('LiteralPrefix','LiteralDirect','ExactPrefix')}
    return dict(rows=rows,duplicate_donors=ties,readout=raw,proof=proof,literal=text,cost=old['bytes'],**compare(metric,training))


def run(mode,out,f257,f348,f357,f381):
    torch.set_float32_matmul_precision('highest')
    cfg,tree,router,pilot,ids,draws = inputs(f257,f348,f357,f381)
    if mode=='preflight':
        out.mkdir(parents=True,exist_ok=True)
        return qualify(out,cfg,tree,router,pilot,f381)
    setup = load(out/'setup.json')
    assert setup.keys()==cfg.keys()|{'checks','observations','pilot'}
    assert all(v==setup[k] for k,v in cfg.items())
    verify = mode=='verify'
    if not verify:
        assert {p.name for p in out.iterdir()}=={'setup.json'}
    training,models = train(out,setup,tree,pilot,draws,verify)
    check_frozen(setup,tree,router)
    metrics = evaluate(out,f381,tree,router,ids,models,training,verify)
    check_frozen(setup,tree,router)
    result = dict(setup=digest(out/'setup.json'),training=training,**metrics)
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print('F387',result['decision'],result['paired'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==7 and sys.argv[1] in ('preflight','run','verify')
    run(sys.argv[1],*map(Path,sys.argv[2:]))
