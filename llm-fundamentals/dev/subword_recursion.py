"""F263. Compare recovery from every depth in two learned trees."""
from pathlib import Path
import math
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

from subword_common import HERE, Step, bind, cosine, digest, fingerprint, load, observations, stream, vector, write
from subword_codec import Codec, payload, restore
from subword_tree import ARMS, BATCH, DEPTHS, Tree, objective

SPEC = HERE.parent/'tasks/00251-subword-recursion.json'
SEED = 2631


def panel(f257,split):
    n,stride = (256,384) if split=='validation' else (2048,768)
    return stream(f257,split)[np.arange(n)[:,None]*stride+np.arange(64)].astype('i8')


def schedule(n):
    starts = np.random.default_rng(SEED).integers(n-63,size=(30000,BATCH))
    rates = cosine(30000,1000,.00025)
    return starts,rates


def fresh(name,f259):
    torch.manual_seed(SEED)
    model = Tree(name)
    prior = torch.load(f259/(name+'.pt'),map_location='cpu',weights_only=True)
    missing,extra = model.load_state_dict(prior,strict=False)
    assert set(missing)=={'levels','queries'} and not extra
    return model.cuda()


def should_stop(h):
    return (all(h[str(i)][1]['acc']-h[str(i)][1]['shuffle']<.1 for i in (5000,10000))
            or all(h[str(i)][0]['acc']<.8 for i in (5000,10000)))


def altered(x,kind):
    donor = x.roll(len(x)//2,0)
    if kind==0:
        return x
    if kind==1:
        return donor
    v = x.clone()
    v[:,kind-2] = donor[:,kind-2]
    return v


@torch.no_grad()
def messages(model,ids):
    store = [[] for _ in DEPTHS]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda',dtype=torch.bfloat16):
        for row in torch.as_tensor(ids,device='cuda').split(BATCH):
            for d,x in enumerate(model.tree(row)):
                store[d].append(x)
    return {f'wire{d}':payload(torch.cat(store[d]).cpu().numpy()) for d in DEPTHS}


@torch.no_grad()
def read_only(model,wires,ids,quick=False,replay=False):
    """Targets enter the scoring reduction only after the complete descent."""
    n = len(ids)
    records = {}
    all_pred,all_loss = [],[]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda',dtype=torch.bfloat16):
        for d in DEPTHS:
            x = restore(wires[f'wire{d}'],'cuda')
            variants,losses = [],[]
            paths = {}
            for k in range(2 if quick else 4):
                preds,costs = [],[]
                for i,r in enumerate(altered(x,k).split(BATCH*(8>>d))):
                    logits,edges = model.descend(r,d)
                    if k==0 and not quick:
                        for key,y in edges.items():
                            paths.setdefault(key,[]).append(y)
                    preds.append(logits.argmax(-1).reshape(-1,64))
                    if quick:
                        continue
                    truth = torch.as_tensor(ids[i*BATCH:(i+1)*BATCH],device='cuda').flatten()
                    z = logits.flatten(0,1).double()
                    if replay:
                        cost = z.logsumexp(-1)-z.gather(1,truth[:,None]).squeeze(-1)
                    else:
                        cost = F.cross_entropy(z,truth,reduction='none')
                    costs.append(cost.reshape(-1,64)/math.log(2))
                variants.append(torch.cat(preds))
                if not quick:
                    losses.append(torch.cat(costs))
            for key,parts in paths.items():
                records[key] = payload(torch.cat(parts).cpu().numpy())
            all_pred.append(torch.stack(variants))
            if not quick:
                all_loss.append(torch.stack(losses))
    pred = torch.stack(all_pred).cpu().numpy().astype('<u2')
    if quick:
        return [dict(acc=float((pred[d,0]==ids).mean()),
                     shuffle=float((pred[d,1]==ids).mean())) for d in DEPTHS]
    return dict(ids=ids,pred=pred,loss=torch.stack(all_loss).cpu().numpy(),**wires,**records)


def evaluate(model,ids):
    return read_only(model,messages(model,ids),ids,quick=True)


def oracle():
    for d in (1,2,3):
        truth = np.arange(4*64).reshape(-1,8<<d)
        children = truth.reshape(-1,2,4<<d)
        assert np.array_equal(children.reshape(truth.shape),truth)
        assert not np.any(children[:,::-1].reshape(truth.shape)==truth)


@torch.no_grad()
def check_wire(model,ids,f259):
    source = torch.tensor(ids[:BATCH],device='cuda')
    leaf = Codec(model.arm)
    leaf.load_state_dict(torch.load(f259/(model.arm+'.pt'),map_location='cpu',weights_only=True))
    leaf.cuda()
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda',dtype=torch.bfloat16):
        h = model.tree(source)
        reference = leaf(source.reshape(-1,8))[0]
        assert torch.equal(model.read(h[0]),reference)
        report = np.load(f259/(model.arm+'.npz'))
        ref_ids = torch.tensor(report['ids'][:256],device='cuda')
        actual = model.decode(model.encode(ref_ids)).argmax(-1)
        expected = torch.tensor(report['pred'][0,:256].astype('i8'),device='cuda')
        assert torch.equal(actual,expected)
        suffix = source.clone()
        suffix[:,32:] = (suffix[:,32:]+1)%10000
        changed = model.tree(suffix)
        for d in range(3):
            a,b = (v[d].reshape(BATCH,2,-1) for v in (h,changed))
            assert torch.equal(a[:,0],b[:,0]) and not torch.equal(a[:,1],b[:,1])
        assert not torch.equal(h[-1],changed[-1])
        source.zero_()
        for d,r in enumerate(h):
            msg = restore(payload(r.cpu().numpy()),'cuda')
            assert torch.equal(msg,r)
            before,path = model.descend(r,d)
            for v in path.values():
                assert torch.equal(v.half().float(),v)
            after,_ = model.descend(msg.roll(1,0),d)
            assert torch.equal(before.roll(1<<d,0),after)
    return float((actual==ref_ids).float().mean())


def preflight(out,f257,f259,setup):
    oracle()
    val = panel(f257,'validation')
    rows = torch.tensor(val[:2*BATCH],device='cuda')
    setup['initial'] = {}
    for name in ARMS:
        model = fresh(name,f259)
        acc = check_wire(model,val,f259)
        assert acc>.98
        before = vector(model)
        step = Step(model,rows[:BATCH],objective)
        assert torch.equal(before,vector(model))
        assert step.opt.state and all(not v.any() for s in step.opt.state.values() for v in s.values())
        for batch,rate in zip(rows.split(BATCH),(0.,.00001),strict=True):
            y = step(batch,torch.tensor(rate,device='cuda'))
            assert torch.isfinite(y).all() and y[1]>0
            assert torch.equal(before,vector(model))==(rate==0.)
        assert all(p.grad.norm()>0 for p in model.parameters())
        assert model.levels.grad.norm(dim=-1).min()>0
        setup['initial'][name] = acc
        print(name,acc,y.tolist())
    v = dict(prior=2,leaf=2,oracle=3,suffix=6,isolation=8,wire=8,gradients=2,updates=4)
    setup['observations'] = observations(SPEC,{k:(0,n) for k,n in v.items()})
    write(out/'setup.json',setup)


def train(out,model,rows,val,starts,lr):
    name = model.arm
    indices = torch.as_tensor(starts,device='cuda')
    rates = torch.as_tensor(lr,device='cuda')
    batch = lambda i: rows[indices[i]].long()
    step = Step(model,batch(0),objective)
    log = torch.empty(len(lr),7,device='cuda')
    h = {}
    torch.cuda.synchronize()
    start = time.monotonic()
    for i in range(len(lr)+1):
        if i:
            log[i-1].copy_(step(batch(i-1),rates[i-1]))
        if i and i%100==0:
            assert torch.isfinite(log[i-100:i]).all()
            if i==100 or i%1000==0:
                print(name,i,'loss',log[i-100:i,0].mean().item(),'elapsed',time.monotonic()-start)
        if i in (0,500,2000,5000,10000,20000,30000):
            current = h[str(i)] = evaluate(model,val)
            print(name,i,'clean',[round(r['acc'],5) for r in current],
                  'donor',[round(r['shuffle'],5) for r in current],time.monotonic()-start)
            if i==10000 and should_stop(h):
                break
    elapsed = time.monotonic()-start
    logpath = out/(name+'-updates.npz')
    np.savez(logpath,starts=starts[:i],rates=lr[:i],log=log[:i].cpu().numpy())
    path = out/(name+'.pt')
    torch.save(model.state_dict(),path)
    return dict(steps=i,seconds=elapsed,history=h,log=digest(logpath),weights=digest(path))


def main(mode,out,f257,f259):
    import audit263
    setup = bind(f257,SPEC,['subword_tree','subword_recursion','subword_codec','test_subword_recursion','audit263'])
    assert '4090' in setup['device']
    prior = load(f259/'verified.json')
    assert prior==load(f259/'scores.json') and prior['setup']==digest(f259/'setup.json')
    old = load(f259/'setup.json')
    assert old['f257']==setup['f257']
    for key in ('subword_codec','subword_model'):
        assert old['code'][key]==setup['code'][key]
    for name in ARMS:
        assert digest(f259/(name+'.pt'))==prior['updates'][name]['weights']
        assert digest(f259/(name+'.npz'))==prior['updates'][name]['raw']
    train_ids = stream(f257,'train')
    starts,lr = schedule(len(train_ids))
    setup.update(f259=digest(f259/'verified.json'),starts=fingerprint(starts))
    out.mkdir(exist_ok=True,parents=True)
    if mode=='preflight':
        return preflight(out,f257,f259,setup)
    known = load(out/'setup.json')
    assert known.pop('initial') and known.pop('observations') and known==setup
    ids = panel(f257,'report')
    if mode=='run':
        assert not list(out.glob('*.pt'))
        rows = torch.tensor(np.asarray(train_ids),device='cuda',dtype=torch.int32).unfold(0,64,1)
        val = panel(f257,'validation')
        arms,updates = {},{}
        for name in ARMS:
            model = fresh(name,f259)
            info = updates[name] = train(out,model,rows,val,starts,lr)
            raw = read_only(model,messages(model,ids),ids)
            path = out/(name+'.npz')
            np.savez(path,**raw)
            info['raw'] = digest(path)
            arms[name] = audit263.measure(raw)
            print(name,'report',[r['clean']['acc'] for r in arms[name]['levels']])
            del raw,model
        data = dict(arms=arms,updates=updates,decision=audit263.decision(arms),setup=digest(out/'setup.json'))
        write(out/'scores.json',data)
    else:
        assert mode=='verify'
        data = load(out/'scores.json')
        err = {}
        for name in ARMS:
            path = out/(name+'.pt')
            assert digest(path)==data['updates'][name]['weights']
            model = Tree(name).cuda()
            model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            prior = dict(np.load(out/(name+'.npz')))
            wires = {k:prior[k] for k in prior if k.startswith('wire')}
            raw = read_only(model,wires,ids,replay=True)
            for k,v in messages(model,ids).items():
                np.testing.assert_array_equal(v,wires[k])
            for k in raw:
                if k!='loss':
                    np.testing.assert_array_equal(raw[k],prior[k])
            err[name] = float(np.abs(raw['loss']-prior['loss']).max())
            assert err[name]<=1e-5, err
            del raw,prior,model
        print(err)
        write(out/'agreement.json',err)
        write(out/'verified.json',data)
    print(data['decision'])


if __name__=='__main__':
    assert __debug__
    main(sys.argv[1],*map(Path,sys.argv[2:]))
