"""F520. One extra live key per training query, selected by a fixed reference."""
import time
import numpy as np
import torch
from torch.nn import functional as F

import recsa_locator as locator
import recsa_mentions as corpus
from recsa_index import embed
from subword_common import cosine, digest, stream

ARMS = ('Random','Hard')
LEFT,RIGHT = 300_000_000,310_000_000
STEPS,CANDIDATES = 2048,512


def sources(f257,lex):
    text = stream(f257,'train')
    a,b = lex['pairs'].T
    assert len(a)==corpus.TRAIN+corpus.VALID and np.all(np.diff(b)>0)
    assert a.min()-24>=15_000_000 and np.all(a+24<b-32) and b.max()+1<LEFT
    labels,complete = lex['labels'],lex['complete']
    names = labels[text[a]]
    assert names.all() and (names==labels[text[b]]).all()
    assert complete[text[a+1]].all() and complete[text[b+1]].all()
    ids = np.flatnonzero((labels[text[LEFT+24:RIGHT-24]]>0)&complete[text[LEFT+25:RIGHT-23]])+LEFT+24
    assert ids[0]-24>=LEFT and ids[-1]+24<RIGHT<=360_000_000
    def masked(rows):
        m = corpus.mask(rows,lex)
        assert np.array_equal(m==corpus.MASK,labels[rows]!=0)
        return m
    k = masked(text[a[:,None]+corpus.OFFSETS])
    q = masked(text[b[:,None]+corpus.QUERY])
    d = masked(text[ids[:,None]+corpus.OFFSETS])
    return (k,q,d),dict(offset=ids,spelling=labels[text[ids]],target=names[:corpus.TRAIN])


def schedule(n):
    rng = np.random.default_rng(5201)
    order = np.stack([rng.permutation(corpus.TRAIN) for _ in range(2)]).reshape(STEPS,128)
    draws = np.stack([rng.choice(n,CANDIDATES,replace=False) for _ in range(STEPS)])
    uniform = rng.integers(CANDIDATES,size=order.shape)
    return order,draws,uniform


@torch.no_grad()
def mine(model,views,metadata,check):
    _,queries,decoys = views
    order,draws,uniform = schedule(len(decoys))
    if check:
        order,draws,uniform = order[:1],draws[:1],uniform[:1]
    h = locator.embed(model,queries[:corpus.TRAIN],1)[0]
    k = locator.embed(model,decoys,0)[0]
    values = []
    for i in range(0,len(order),16):
        sl = slice(i,i+16)
        z = torch.bmm(h[order[sl]],k[draws[sl]].transpose(1,2))
        best,index = z.max(2)
        rand = torch.as_tensor(uniform[sl],device=z.device)
        values.append((index,best,z.gather(2,rand[...,None])[...,0]))
    index,high,random = (torch.cat(x).cpu().numpy() for x in zip(*values))
    assert np.isfinite(high).all() and np.isfinite(random).all()
    assert np.all(high>=random) and high.mean()>random.mean()
    hard = np.take_along_axis(draws,index,axis=1)
    easy = np.take_along_axis(draws,uniform,axis=1)
    return dict(metadata,order=order,draws=draws,Hard=hard,Random=easy,
                Hard_cos=high,Random_cos=random,h=h.cpu().numpy(),k=k.cpu().numpy())


def stats(mined):
    out = dict(keys=len(mined['k']),queries=len(mined['h']),comparisons=int(mined['order'].size*CANDIDATES))
    for name in ARMS:
        ids = mined[name]
        collisions = mined['spelling'][ids]==mined['target'][mined['order']]
        out[name] = dict(cosine=float(mined[name+'_cos'].mean()),same=int(collisions.sum()),
                         unique=len(np.unique(ids)))
    return out


def objective(k,q,extra):
    target = torch.arange(len(q),device=q.device)
    z = (q@k.T)/.07
    held = (q*extra).sum(1,keepdim=True)/.07
    x = torch.cat([z,held],1)
    return (F.cross_entropy(x,target)+F.cross_entropy(z.T,target))*.5


def update(model,opt,k,q,extra,rate,check=False):
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        bank = model(torch.cat([k,extra]),0)
        h = model(q,1)
    a,b = bank.chunk(2)
    loss = objective(a,h,b)
    if check:
        with torch.no_grad():
            z = h@a.T/.07
            ref = (torch.logsumexp(torch.cat([z,(h*b).sum(1)[:,None]/.07],1),1)
                   +torch.logsumexp(z,0)-2*z.diagonal()).mean()/2
            torch.testing.assert_close(loss,ref)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    opt.param_groups[0]['lr'] = float(rate)
    opt.step()
    return torch.stack((loss.detach(),norm))


def fit(out,f441,name,views,mined,mode):
    check,verify = mode=='preflight',mode=='verify'
    model = embed(f441).train()
    table = model.words.clone()
    initial = model.project.weight.detach().clone()
    k,q,d = [torch.as_tensor(x,device='cuda',dtype=torch.long) for x in views]
    rows,extra = [torch.as_tensor(mined[x],device='cuda') for x in ('order',name)]
    opt = torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=.01,fused=True)
    rates = cosine(STEPS,64,.0001)
    levels,weights,history = [],[],[]
    log = out/(name+'.npz')
    start = time.perf_counter()
    for i,lr in enumerate(rates,1):
        if not verify:
            r = rows[i-1]
            history.append(update(model,opt,k[r],q[r],d[extra[i-1]],lr,check))
            if check:
                assert torch.isfinite(history[0]).all() and history[0][1]>0
                break
            if i%256==0:
                block = torch.stack(history[-256:]).cpu().numpy()
                assert np.isfinite(block).all()
                print(name,i,block.mean(0),round(time.perf_counter()-start,1),flush=True)
        if i in (512,STEPS):
            path = out/f'{name}-{i}.pt'
            if verify:
                model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            level = locator.validate(model,k,q)
            assert level>=.05 and torch.equal(table,model.words)
            levels.append(level)
            if not verify:
                torch.save(model.state_dict(),path)
            weights.append(digest(path))
            print(name,'validation',i,level,flush=True)
    assert torch.equal(table,model.words) and not torch.equal(initial,model.project.weight)
    if check:
        return history[0].cpu().tolist()
    if not verify:
        np.savez(log,rates=rates,history=torch.stack(history).cpu().numpy(),
                 seconds=time.perf_counter()-start,validation=levels)
    with np.load(log) as rec:
        np.testing.assert_array_equal(rec['validation'],levels)
        np.testing.assert_array_equal(rec['rates'],rates)
        seconds = float(rec['seconds'])
    return model.eval(),dict(log=digest(log),weights=weights,validation=levels,seconds=seconds)
