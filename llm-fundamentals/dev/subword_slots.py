"""F259. Matched one-level codecs and interventions on the transmitted bytes."""
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

from subword_model import FIRST, WORDS
from subword_common import (Step, bind, cosine, digest, fingerprint, HERE, load,
                            observations, stream, vector, write)
from subword_codec import ARMS, BATCH, Codec, objective, payload, restore

SEED = 2591
SPEC = HERE.parent/'tasks/00247-subword-slots.json'


def panel(f257, split):
    n, stride = (16384,120) if split=='report' else (2048,60)
    return stream(f257,split)[stride*np.arange(n)[:,None]+np.arange(8)].astype('i8')


def fresh(arm):
    torch.manual_seed(SEED)
    return Codec(arm).cuda()


@torch.no_grad()
def interventions(model, ids, saved=None, quick=False):
    """Generate the whole payload, forget inputs, then decode all variants."""
    device = next(model.parameters()).device
    x = torch.as_tensor(ids, device=device)
    if saved is not None:
        x = torch.zeros_like(x)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda',dtype=torch.bfloat16):
        if saved is None:
            msg = torch.cat([model.encode(b) for b in x.split(BATCH)])
            raw = payload(msg.cpu().numpy())
            del msg
        else:
            raw = saved
        del x
        clean = restore(raw,device)
        other = clean.roll(len(clean)//2,0)
        messages = [clean,other]
        if not quick:
            messages += [torch.stack((other[:,0],clean[:,1]),1),
                         torch.stack((clean[:,0],other[:,1]),1), clean.flip(1)]
        predictions, losses = [], []
        for message in messages:
            preds, costs = [], []
            for i, batch in enumerate(message.split(BATCH)):
                logits = model.decode(batch).float()
                preds.append(logits.argmax(-1))
                if not quick:
                    truth = torch.as_tensor(ids[i*BATCH:(i+1)*BATCH],device=device)
                    if saved is not None:
                        cost = logits.logsumexp(-1)-logits.gather(-1,truth[...,None]).squeeze(-1)
                    else:
                        cost = F.cross_entropy(logits.flatten(0,1),truth.flatten(),
                                               reduction='none').reshape_as(truth)
                    costs.append(cost/math.log(2))
            predictions.append(torch.cat(preds))
            if not quick:
                losses.append(torch.cat(costs))
        pred = torch.stack(predictions).cpu().numpy()
        if quick:
            return raw, pred
        return dict(ids=ids, pred=pred.astype('<u2'), loss=torch.stack(losses).cpu().numpy(),
                    vectors=model.values(clean).cpu().numpy(),wire=raw,
                    codes=clean.cpu().numpy().astype('<u2') if clean.ndim==2 else np.empty(0,'<u2'))


def history_row(model, ids):
    raw, pred = interventions(model,ids,quick=True)
    unique, counts = np.unique(raw.view(f'V{raw.shape[1]}'),return_counts=True)
    return dict(pairs=len(unique),top=float(counts.max()/len(raw)),
                acc=float((pred[0]==ids).mean()), shuffle=float((pred[1]==ids).mean()))


def check_arm(model, xy):
    from subword_codec import unpack
    test = xy[:BATCH].clone()
    with torch.no_grad(),sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda',dtype=torch.bfloat16):
        msg = model.encode(test)
        raw = payload(msg.cpu().numpy())
        got = restore(raw,test.device)
        assert torch.equal(msg,got)
        if msg.ndim==2:
            assert np.array_equal(unpack(raw),msg.cpu().numpy())
            _,v,_ = model.channel(model.requests(test))
            assert torch.equal(v,model.values(got))
        logits = model.decode(got)
        torch.testing.assert_close(logits,model(test)[0],rtol=0,atol=0)
        x = model.base.table(test)
        h = model.base.hidden(x)
        x[:,4:] = 0
        assert torch.equal(h[:,:4],model.base.hidden(x)[:,:4])
        test.zero_()
        assert torch.equal(logits,model.decode(restore(raw,test.device)))
        assert logits.isfinite().all()
    before = vector(model)
    step = Step(model,xy[:BATCH],objective)
    for batch, lr in zip(xy.split(BATCH),[0.,.00005],strict=True):
        y = step(batch,torch.tensor(lr,device='cuda'))
        assert torch.isfinite(y).all() and y[1]>0
        assert torch.equal(vector(model),before)==(lr==0)
    grad = model.base.table.weight.grad
    assert model.positions.grad.abs().sum()>0 and grad[:WORDS].abs().sum()>0
    if model.arm!='Mean':
        assert grad[WORDS:FIRST].abs().sum()>0
    assert (grad[FIRST:].abs().sum()>0).item() == (model.arm=='Hard')
    return fingerprint(raw)


def preflight(out, f257, setup):
    val = panel(f257,'validation')
    packed = val[:BATCH].astype('<u2').tobytes()
    assert np.array_equal(np.frombuffer(packed,dtype='<u2'),val[:BATCH].ravel())
    changed = bytearray(packed)
    changed[7] ^= 2
    assert fingerprint(np.frombuffer(packed,dtype='u1')) != fingerprint(np.frombuffer(changed,dtype='u1'))
    xy = torch.as_tensor(val[:2*BATCH],device='cuda')
    init = set()
    signatures = {}
    for arm in ARMS:
        model = fresh(arm)
        init.add(fingerprint(vector(model).cpu().numpy()))
        signatures[arm] = check_arm(model,xy)
        print(arm,signatures[arm])
    assert len(init)==1 and len(set(signatures.values()))==3
    values = dict(packed=3,identity=2048,isolation=3,causal=3,hard=512,
                  damage=1,wire=3,gradients=3,updates=6)
    setup.update(signatures=signatures,initial=init.pop(),
                 observations=observations(SPEC,{k:(0,n) for k,n in values.items()}))
    write(out/'setup.json',setup)


def schedule(length, steps, seed, warm=400, peak=.0005):
    starts = np.random.default_rng(seed).integers(length-7,size=(steps,BATCH))
    return starts, cosine(steps,warm,peak)


def collapsed(h):
    return h['top']>.95 and h['acc']-h['shuffle']<.01


def train(out,name,model,train_data,val,starts,rates):
    count = len(starts)
    indices = torch.as_tensor(starts,device='cuda')
    lr = torch.as_tensor(rates,device='cuda')
    rows = train_data.unfold(0,8,1)
    batch = lambda i: rows[indices[i]].long()
    step = Step(model,batch(0),objective)
    log = torch.empty(count,4,device='cuda')
    history = {}
    torch.cuda.synchronize()
    start = time.monotonic()
    for i in range(count+1):
        if i:
            log[i-1].copy_(step(batch(i-1),lr[i-1]))
        if i and (i%100==0 or i==count):
            assert torch.isfinite(log[max(i-100,0):i]).all()
        if i in (0,500,2000,5000,10000,20000,50000,count):
            result = history_row(model,val)
            history[str(i)] = result
            print(name,i,result,round(time.monotonic()-start,2))
            if i==5000 and collapsed(result) and collapsed(history['2000']):
                break
    elapsed = time.monotonic()-start
    logpath = out/(name+'-updates.npz')
    np.savez(logpath,starts=starts[:i],rates=rates[:i],log=log[:i].cpu().numpy())
    path = out/(name+'.pt')
    torch.save(model.state_dict(),path)
    return dict(steps=i,seconds=elapsed,history=history,log=digest(logpath),weights=digest(path))


def save_panel(out,name,model,ids,record):
    from audit259 import measure
    raw = interventions(model,ids)
    path = out/(name+'.npz')
    np.savez(path,**raw)
    record['raw'] = digest(path)
    if not raw['codes'].size:
        raw['codes'] = None
    return measure(**raw)


def replay(out,name,model,ids,record):
    path = out/(name+'.npz')
    checkpoint = out/(name+'.pt')
    assert record['raw']==digest(path) and record['weights']==digest(checkpoint)
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    raw = dict(np.load(path))
    assert np.array_equal(raw['ids'],ids)
    with torch.no_grad(),sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda',dtype=torch.bfloat16):
        x = torch.as_tensor(ids,device='cuda')
        msg = torch.cat([model.encode(b) for b in x.split(BATCH)])
        assert np.array_equal(raw['wire'],payload(msg.cpu().numpy()))
    back = interventions(model,ids,raw['wire'])
    for k in back:
        if k!='loss':
            assert np.array_equal(back[k],raw[k]), k
    err = float(abs(back['loss']-raw['loss']).max())
    assert err<=1e-5, err
    return err


def execute(out,f257):
    from audit259 import decision
    train_ids = stream(f257,'train')
    x = torch.tensor(np.asarray(train_ids),device='cuda',dtype=torch.int32)
    order, lr = schedule(len(x),10000,SEED)
    val = panel(f257,'validation')
    ids = panel(f257,'report')
    arms, updates = {}, {}
    for name in ARMS:
        model = fresh(name)
        assert vector(model).isfinite().all()
        info = updates[name] = train(out,name,model,x,val,order,lr)
        arm = arms[name] = save_panel(out,name,model,ids,info)
        print(name,arm['clean'])
    return dict(arms=arms,updates=updates,decision=decision(arms),setup=digest(out/'setup.json'))


def main(mode,out,f257):
    setup = bind(f257,SPEC,['subword_codec','subword_slots','test_subword_slots','audit259'])
    assert '3090' in setup['device']
    out.mkdir(exist_ok=True,parents=True)
    if mode=='preflight':
        return preflight(out,f257,setup)
    actual = load(out/'setup.json')
    for k in ('signatures','initial','observations'):
        assert actual.pop(k)
    assert setup==actual
    if mode=='run':
        assert not list(out.glob('*.pt'))
        result = execute(out,f257)
        write(out/'scores.json',result)
    else:
        assert mode=='verify'
        result = load(out/'scores.json')
        ids = panel(f257,'report')
        agreement = {k:replay(out,k,fresh(k),ids,result['updates'][k]) for k in ARMS}
        print(agreement)
        write(out/'agreement.json',agreement)
        write(out/'verified.json',result)
    print(result['decision'])


if __name__=='__main__':
    assert __debug__
    main(sys.argv[1],*map(Path,sys.argv[2:]))
