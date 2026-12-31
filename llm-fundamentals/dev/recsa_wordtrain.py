"""F534. Continue the F520 locator with an extra same-style competitor."""
import time
import numpy as np
import torch
import recsa_distractors as previous
import recsa_index as index
import recsa_locator as locator
import recsa_wordbank as bank
from subword_common import cosine,digest,load

TRAIN,STEPS = bank.TRAIN,bank.STEPS
CHECKS = (512,1024,2048,3072,4096)
ARMS = ('Random','Hard')


def frozen(root):
    model = index.embed(bank.path(root,441))
    table = model.words.clone()
    model.load_state_dict(torch.load(bank.path(root,520)/'Hard-2048.pt',map_location='cpu',weights_only=True))
    assert torch.equal(model.words,table)
    return model.eval()


def replay(model,root,text):
    old = dict(np.load(bank.path(root,441)/'pairs.npz'))
    a,b = old['pairs'].T
    def view(index):
        z = np.where(old['labels'][text[index]]>0,bank.MASK,text[index])
        return torch.as_tensor(z,dtype=torch.long,device='cuda')
    value = locator.validate(model,view(a[:,None]+bank.OFFSET),view(b[:,None]+bank.QUERY))
    assert value==load(bank.path(root,520)/'verified.json')['training']['Hard']['validation'][-1]
    return value


def sampling(kinds):
    rng = np.random.default_rng(5341)
    order = np.stack([rng.permutation(TRAIN) for _ in range(8)]).reshape(STEPS,128)
    pools = [np.flatnonzero(kinds==i) for i in (0,1)]
    candidates = np.stack([[p[rng.choice(len(p),512,replace=False)] for p in pools]
                           for _ in range(STEPS)])
    return order,candidates,rng.integers(512,size=order.shape)


@torch.no_grad()
def mine(model,d,extra,pilot):
    order,draw,index = sampling(d['kind'])
    if pilot:
        order,draw,index = order[:1],draw[:1],index[:1]
    style = d['positive'][order].astype('i8')
    h = locator.embed(model,d['query'][:TRAIN],1)[0]
    k = locator.embed(model,extra,0)[0]
    high,hard,random = [],[],[]
    for i in range(0,len(order),16):
        sl = slice(i,i+16)
        # One 512-candidate pool for each style. Only compare rows within a style.
        result = torch.empty((len(order[sl]),128,512),device='cuda')
        for j in range(2):
            # Stack equal-sized candidate sets. Discard the other style before selection.
            s = torch.bmm(h[order[sl]],k[draw[sl,j]].transpose(1,2))
            result = torch.where(torch.as_tensor(style[sl]==j,device='cuda')[...,None],s,result)
        best,choice = result.max(2)
        high.append(best)
        hard.append(choice)
        random.append(result.gather(2,torch.as_tensor(index[sl],device='cuda')[...,None])[...,0])
    top = torch.cat(hard).cpu().numpy()
    first = torch.cat(high).cpu().numpy()
    baseline = torch.cat(random).cpu().numpy()
    assert np.isfinite(first).all() and np.isfinite(baseline).all()
    assert np.all(first>=baseline) and first.mean()>baseline.mean()
    def take(ids):
        rows = draw[np.arange(len(order))[:,None],style,ids]
        np.testing.assert_array_equal(d['kind'][rows],style)
        return rows
    return dict(order=order,draw=draw,k=k.cpu().numpy(),h=h.cpu().numpy(),Random=take(index),Hard=take(top),
                Random_cos=baseline,Hard_cos=first)


def stats(mined,text,d):
    target = text[d['pairs'][mined['order'],0]]
    record = {}
    for arm in ARMS:
        ids = d['offset'][mined[arm]]
        record[arm] = dict(similarity=float(mined[arm+'_cos'].mean()),
                           different_positions=len(np.unique(ids)),same_word=int((text[ids]==target).sum()))
    return record


@torch.no_grad()
def validate(model,k,q):
    evaluated = []
    for a,b in zip(k[TRAIN:].split(128),q[TRAIN:].split(128),strict=True):
        scores = locator.similarity(model,a,b)
        assert torch.isfinite(scores).all()
        evaluated.append(scores.argmax(1)==torch.arange(len(a),device=a.device))
    return float(torch.cat(evaluated).float().mean())


def fit(mode,out,root,d,extra,mined,arm):
    pilot,verify = mode=='preflight',mode=='verify'
    model = frozen(root).train()
    table,start = model.words.clone(),model.project.weight.detach().clone()
    k,q,x,rows,neg = [torch.as_tensor(a,device='cuda',dtype=torch.long)
                      for a in (d['key'],d['query'],extra,mined['order'],mined[arm])]
    rate = cosine(STEPS,128,.0001)
    opt = torch.optim.AdamW(model.parameters(),lr=.0001,fused=True,weight_decay=.01)
    levels,history,files = [validate(model,k,q)],[],[]
    timer = time.perf_counter()
    log = out/(arm+'-training.npz')
    for step,lr in enumerate(rate,1):
        if not verify:
            r = rows[step-1]
            history.append(previous.update(model,opt,k[r],q[r],x[neg[step-1]],lr,pilot))
            if pilot:
                assert torch.isfinite(history[0]).all() and (history[0]>0).all()
                assert torch.equal(model.words,table) and not torch.equal(model.project.weight,start)
                return dict(validation=levels[0],update=history[0].cpu().tolist())
            if step%512==0:
                block = torch.stack(history[-512:]).cpu().numpy()
                assert np.isfinite(block).all()
                print(arm,step,'loss/norm',block.mean(0),'seconds',round(time.perf_counter()-timer,1),flush=True)
        if step in CHECKS:
            path = out/f'{arm}-{step}.pt'
            if verify:
                model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            levels.append(validate(model,k,q))
            print(arm,step,'validation',levels[-1],flush=True)
            assert step!=512 or levels[-1]>=.05
            assert torch.equal(model.words,table) and not torch.equal(start,model.project.weight)
            if not verify:
                torch.save(model.state_dict(),path)
            files.append(digest(path))
    if not verify:
        np.savez(log,rate=rate,validation=levels,seconds=time.perf_counter()-timer,
                 history=torch.stack(history).cpu().numpy())
    with np.load(log) as saved:
        np.testing.assert_array_equal(saved['validation'],levels)
        np.testing.assert_array_equal(saved['rate'],rate)
        seconds = float(saved['seconds'])
    return model.eval(),dict(validation=levels,log=digest(log),weights=files,seconds=seconds)
