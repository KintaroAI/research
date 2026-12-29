"""F198. Compress completed 64-byte intervals via eight F190 messages and one root."""

from pathlib import Path
import sys
import time

import numpy as np
import torch

from crossed_graph import digest, write
import latent_codec as codec
import latent_message as sender
import search_reader as reader
import search_routes as audit
import summary_source as common

SPEC = common.SPECS/'00186-summary-recursive.json'
T = common.T
SPAN = codec.SPAN
ROOT = SPAN**2
WIDTH = codec.D
PER_ROW = T//ROOT
KINDS = sender.KINDS


def boundaries(raw, width=T):
    """Rows reset source attention. Each boundary target is the subsequent byte."""
    assert width % ROOT == 0 and (len(raw)-1) % width == 0
    text = raw[:-1].reshape(-1, width)
    targets = raw[1:].reshape(-1, width)[:,ROOT-1::ROOT]
    np.testing.assert_array_equal(targets.ravel(), raw[ROOT::ROOT])
    return text, targets.copy()


def records(cache, name, first, n):
    raw = np.fromfile(cache/(name+'.bin'), 'u1', offset=first*T, count=n*T+1)
    assert len(raw) == n*T+1
    x,y = boundaries(raw)
    return torch.as_tensor(x, device='cuda'),torch.as_tensor(y, device='cuda')


def exchange(z, per_row=PER_ROW):
    """Match offset inside the passage while changing the donor passage."""
    assert len(z)>per_row and len(z)%per_row==0
    return z.roll(per_row,0)


def archive(path, values, verify):
    """Raw little-endian FP32 payload. Only this tensor reaches the next decoder."""
    data = values.detach().cpu().numpy().astype('<f4', copy=False)
    assert data.ndim == 2 and data.shape[1] == WIDTH and np.isfinite(data).all()
    if not verify:
        data.tofile(path)
    assert path.stat().st_size == len(values)*WIDTH*4
    x = np.fromfile(path, dtype='<f4').reshape(-1, WIDTH)
    np.testing.assert_array_equal(x, data)
    return torch.as_tensor(x,device=values.device)


@torch.no_grad()
def source(models, x):
    """True states [blocks, 8, 8, 256]. Completed children [blocks, 8, 256]."""
    src,first,_,mu,scale = models
    h = (codec.lower(src,x)-mu)/scale
    states = h.view(-1,SPAN,SPAN,WIDTH)
    child = torch.cat([first.encode(z) for z in states.flatten(0,1).split(1024)])
    assert states.isfinite().all() and child.isfinite().all()
    return states,child.view(-1,SPAN,WIDTH)


def extract(models,x):
    parts = [source(models,a) for a in x.split(4)]
    return tuple(torch.cat(g) for g in zip(*parts,strict=True))


def standardize(x,stats):
    mean,sd = stats
    return (x-mean)/sd


@torch.no_grad()
def expand(m, root, stats):
    mean,sd = stats
    assert root.ndim==2 and root.shape[1]==WIDTH
    child = m.decoder(root)*sd+mean
    assert child.isfinite().all()
    return child


@torch.no_grad()
def children(models, child):
    """Two frozen routes from the same recovered messages. Neither gets the original."""
    _,first,recipient,_,_ = models
    states,pred = [],[]
    for x in child.flatten(0,1).split(1024):
        states.append(first.decoder(x))
        logits = recipient(x)
        assert logits.isfinite().all()
        pred.append(logits.argmax(-1).byte())
    z = torch.cat(states).view(-1,SPAN,SPAN,WIDTH)
    assert z.isfinite().all()
    return z,torch.cat(pred).view(-1,SPAN,SPAN)


@torch.no_grad()
def upper(models,z):
    src,_,_,mu,scale = models
    # The whole group is available to its decoder. Discard every interior forecast.
    rows = z.reshape(-1,T,WIDTH)
    logits = torch.cat([codec.upper(src,row*scale+mu,span=ROOT) for row in rows.split(2)])
    assert logits.isfinite().all()
    return logits.reshape(-1,256)


def agreement(x,y):
    return float((x.argmax(-1)==y.argmax(-1)).double().mean())


def byte_scores(pred,gold):
    hit = (pred==gold)
    assert hit.ndim==3 and hit.shape[1:]==(SPAN,SPAN)
    groups = hit.all(2)
    whole = groups.all(1)
    return dict(byte=float(hit.mean()),exact8=float(groups.mean()),exact64=float(whole.mean()),
                correct=int(hit.sum()),complete8=int(groups.sum()),complete64=int(whole.sum()),
                n=len(hit),child_slots=hit.mean((0,2)).tolist(),positions=hit.mean(0).tolist())


def hidden_scores(y,target):
    """Return squared residual and baseline error for every child and interval."""
    axes = tuple(range(2,y.ndim))
    err = (y-target).square().mean(axes)
    base = target.square().mean(axes)
    stats = torch.stack([err,base],2).cpu().numpy().astype(float)
    a,b = stats.mean((0,1))
    return stats,dict(mse=float(a),relative=float(a/b),slots=stats[:,:,0].mean(0).tolist())


def boundary_scores(logits,native,labels):
    y = labels.long().flatten()
    assert logits.shape==(len(y),256)
    error = reader.check_score(logits, y)
    assert error<=1e-4
    score = reader.score(logits,y).cpu().numpy().astype(float)
    guess = logits.argmax(-1).byte().cpu().numpy()
    stats = dict(bpb=float(score[:,0].mean()),byte_error=float(score[:,1].mean()),
                 agree=agreement(logits,native), check=error, boundaries=len(y))
    return stats,dict(loss=score[:,0],guess=guess,target=y.byte().cpu().numpy(),
                      logits=logits.cpu().numpy())


def preflight(models,train,stats,valid,labels):
    states,child = extract(models,valid)
    groups = standardize(child,stats)
    # Compare against the original forward pass at the exact scoring positions.
    src = models[0]
    with torch.no_grad():
        direct = src(valid.long())[:,ROOT-1::ROOT].reshape(-1,256)
        native = upper(models,states)
        split = float(abs(direct-native).max())
        z,pred = children(models,child)
        restored = upper(models,z)
        _,shift = children(models,exchange(child))
        gold = valid.view(-1,SPAN,SPAN)
        match = (pred==gold).double()
        weakest = float(match.mean((0,2)).min())
        damage = float(match.mean()-(shift==gold).double().mean())
        choice = agreement(restored,direct)
        score = max(reader.check_score(x,labels.long().flatten()) for x in (native,restored))
        changed = valid.clone()
        changed[:,T//2:] = 255-changed[:,T//2:]
        edited = standardize(extract(models,changed)[1],stats)
        np.testing.assert_array_equal(groups.view(len(valid),PER_ROW,SPAN,WIDTH)[:,:PER_ROW//2].cpu().numpy(),
                                      edited.view(len(valid),PER_ROW,SPAN,WIDTH)[:,:PER_ROW//2].cpu().numpy())
    starts = {}
    movement,leak,isolation = [],[],[]
    for kind in KINDS:
        m = codec.init(kind).cuda()
        for name,value in m.state_dict().items():
            if name in starts:
                assert torch.equal(value,starts[name])
            starts[name]=value.clone()
        opt = sender.optimizer(m)
        saved = m.decoder.output.weight.detach().clone()
        update = sender.update(m,opt,train[:128],80)
        assert update.isfinite().all() and update[1]>0
        assert all(int(opt.state[p]['step'])==1 and p.grad.isfinite().all() for p in m.parameters())
        movement.append(float(abs(saved-m.decoder.output.weight.detach()).max()))
        with torch.no_grad():
            root = m.encode(groups)
            normal = expand(m,root,stats)
            donor = expand(m,exchange(root),stats)
            isolation.append(float(abs(exchange(normal)-donor).max()))
            alternate = expand(m,m.encode(edited),stats)
            before = upper(models,children(models,normal)[0])
            after = upper(models,children(models,alternate)[0])
            changes = abs(after-before).view(len(valid),PER_ROW,256)
            leak.append(float(changes[:,:PER_ROW//2].max()))
            assert float(changes[:,PER_ROW//2:].max())>1e-4
    n = labels.numel()
    checks = {
        ('errors','identity'):(0,3), ('min','bytes'):(weakest,SPAN),
        ('min','boundary'):(choice,n), ('min','roll'):(damage,len(groups)*SPAN),
        ('min','movement'):(min(movement),len(movement)), ('errors','starts'):(0,len(KINDS)),
        ('max','split'):(split,n), ('max','future'):(max(leak),len(leak)),
        ('max','isolation'):(max(isolation),len(isolation)), ('max','scoring'):(score,n)}
    print('admission',checks,flush=True)
    return dict(observations=common.observations(SPEC,checks),
                validation_slots=match.mean((0,2)).cpu().tolist())


@torch.no_grad()
def evaluate(models,states,child,native,report,labels,out,verify,kind,m=None,stats=None):
    reference = kind=='Children'
    if reference:
        assert m is None
        estimate = child
        record = dict(payload_per_group=SPAN*WIDTH*4)
    else:
        groups = standardize(child,stats)
        path = out/(kind+'.bin')
        root = archive(path,m.encode(groups),verify)
        estimate = expand(m,root,stats)
        record = dict(payload=digest(path),payload_per_group=path.stat().st_size//len(groups))
    recon,pred = children(models,estimate)
    scores,raw = boundary_scores(upper(models,recon),native,labels)
    raw['gold'] = report.view(-1,SPAN,SPAN).cpu().numpy()
    raw['pred'] = pred.cpu().numpy()
    raw['child'],record['child'] = hidden_scores(estimate,child)
    raw['state'],record['state'] = hidden_scores(recon,states)
    record.update(boundary=scores,words=byte_scores(raw['pred'],raw['gold']))
    del recon
    moved = exchange(child) if reference else expand(m,exchange(root),stats)
    donor,guesses = children(models,moved)
    raw['donor'],record['donor'] = hidden_scores(donor,states)
    raw['reassigned'] = guesses.cpu().numpy()
    record['reassigned'] = byte_scores(raw['reassigned'],raw['gold'])
    np.testing.assert_array_equal(raw['reassigned'],np.roll(raw['pred'],PER_ROW,axis=0))
    del donor
    if not reference:
        swapped = expand(m,m.encode(groups.flip(1)),stats)
        reversed_states,reversed_pred = children(models,swapped)
        raw['reverse'],record['reverse'] = hidden_scores(reversed_states,states)
        raw['reversed'] = reversed_pred.cpu().numpy()
        record['reversed'] = byte_scores(raw['reversed'],raw['gold'])
        record['follow'] = byte_scores(raw['reversed'],raw['gold'][:,::-1,:])
    record['rows'] = common.persist(out/(kind+'.npz'),raw,verify)
    print(kind,'relative state MSE, child MSE, byte, exact8, exact64, bpb, agreement',
          *[round(v,6) for v in (record['state']['relative'],record['child']['mse'],
                                 record['words']['byte'],record['words']['exact8'],
                                 record['words']['exact64'],scores['bpb'],scores['agree'])],flush=True)
    return record


def qualified(child):
    return min(child['words']['child_slots'])>=.95 and child['boundary']['agree']>=.75


def decision(results):
    if not qualified(results['Children']):
        return dict(decision='inconclusive',reference=False,checks={})
    mean,base,chosen = [results[k] for k in KINDS]
    alternatives = (mean,base)
    checks = dict(
        state=chosen['state']['mse']<=.90*min(a['state']['mse'] for a in alternatives),
        reverse=chosen['reverse']['mse']>=1.10*chosen['state']['mse'],
        byte=chosen['words']['byte']-max(a['words']['byte'] for a in alternatives)>=.05,
        donor=chosen['words']['byte']-chosen['reassigned']['byte']>=.10,
        bpb=chosen['boundary']['bpb']<min(a['boundary']['bpb'] for a in alternatives))
    passed = 'success' if all(checks.values()) else 'inconclusive'
    if not (checks['state'] and checks['reverse']):
        passed = 'negative'
    return dict(decision=passed,reference=True,checks=checks)


def sizes(models):
    def charge(m):
        return sum(p.numel()*p.element_size() for p in m.parameters())
    return dict(source=charge(models[0]), first_codec=charge(models[1]), recipient=charge(models[2]),
                first_stats=4*(WIDTH+1), root_stats=4*(WIDTH+1), states_per_group=4*WIDTH*ROOT)


def main(mode,out,cache,archive_dir,prior,trained,phrases):
    info,models = common.load(SPEC,__file__,cache,archive_dir,prior,trained,phrases)
    out.mkdir(exist_ok=True,parents=True)
    gate = out/'setup.json'
    raw = np.fromfile(cache/'train.bin','u1',offset=384*T,count=128*T).reshape(128,T)
    valid,label = records(cache,'validation',18,4)
    report,target = records(cache,'report',384,32)
    assert len(set(map(bytes,[*raw,*valid.cpu().numpy(),*report.cpu().numpy()])))==164
    chunks = torch.as_tensor(raw,device='cuda').split(4)
    examples = torch.cat([source(models,x)[1] for x in chunks])
    stats = sender.normalization(examples)
    train = standardize(examples,stats)
    assert train.shape==(128*PER_ROW,SPAN,WIDTH) and train.isfinite().all()
    if mode=='preflight':
        write(gate,dict(info,**preflight(models,train,stats,valid,label)))
        return
    verify = mode=='verify'
    setup = audit.load(gate)
    assert mode in ('run','verify') and all(setup[k]==v for k,v in info.items())
    val = standardize(extract(models,valid)[1],stats)
    states,child = extract(models,report)
    native = upper(models,states)
    ref,arrays = boundary_scores(native,native,target)
    results = dict(Native=dict(boundary=ref,rows=common.persist(out/'Native.npz',arrays,verify)))
    print('Native bpb',ref['bpb'],flush=True)
    results['Children'] = evaluate(models,states,child,native,report,target,out,verify,'Children')
    if qualified(results['Children']):
        order = torch.randint(len(train),(sender.STEPS,128),device='cuda',
                              generator=torch.Generator(device='cuda').manual_seed(1980))
        for kind in KINDS:
            path = out/(kind+'.pt')
            if not verify:
                torch.cuda.synchronize()
                start = time.monotonic()
                sender.fit(kind,train,val,order,path,stats)
                torch.cuda.synchronize()
                write(out/(kind+'-cost.json'),dict(seconds=time.monotonic()-start))
            m,ckpt = sender.load(path)
            assert ckpt['kind']==kind and all(torch.equal(a,b) for a,b in zip(stats,[ckpt['mu'],ckpt['scale']]))
            assert ckpt['history'].shape==(sender.STEPS,2) and ckpt['history'].isfinite().all()
            assert ckpt['trace'][str(sender.STEPS)] == sender.error(m,val)
            result = evaluate(models,states,child,native,report,target,out,verify,kind,m,stats)
            result.update(weights=digest(path), trace=ckpt['trace'],
                          seconds=audit.load(out/(kind+'-cost.json'))['seconds'],
                          parameter_bytes=sum(p.numel()*p.element_size() for p in m.parameters()))
            results[kind] = result
    obj = dict(setup=digest(gate),bytes=sizes(models),results=results,**decision(results))
    common.done(out,obj,verify)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
