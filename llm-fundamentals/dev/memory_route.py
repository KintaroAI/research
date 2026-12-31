"""F599. Distill six attention coefficients from frozen reader decisions."""
import random
import time

import torch
from torch.nn import functional as F

from memory_interruptions import schedule,search,Values
from memory_recall import Return
from memory_conclusion import checksum
from memory_reader import load,save
import memory_boxes as boxes

FITS=("student","shuffle599","shuffle600","shuffle601")
STEPS=512


def features(a,b,question):
    """A and B each have two clauses, each with two vectors."""
    n=len(a)
    one,two=[F.normalize(t.float().view(n,2,2,-1),dim=-1) for t in (a,b)]
    query=F.normalize(question.float().view(n,-1),dim=-1)
    return (torch.einsum("nf,nixf->nix",query,one),
            torch.einsum("nixf,njyf->nijxy",one,two))


def follow(hops,coeff):
    one,two=hops
    p=(one@coeff[:2]).softmax(1)
    scores=two.flatten(3)@coeff[2:]
    y=(p[:,None,:]@scores.softmax(-1)).squeeze(1)
    return y,p


def fit(hops,labels,steps=STEPS,initial=0.):
    w=torch.full((6,),float(initial),device=labels.device,requires_grad=True)
    opt=torch.optim.Adam([w],lr=.05)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        y,_=follow(hops,w)
        loss=F.nll_loss(y.clamp(min=1e-20).log(),labels)
        loss.backward()
        assert torch.isfinite(w.grad).all()
        opt.step()
    assert torch.isfinite(w).all() and w.numel()==6 and w.norm()>0
    return w.detach(),float(loss.detach())


def decide(q,b,p):
    x=q.argmax(-1)
    y=p.argmax(-1)
    return b[torch.arange(len(b),device=b.device),2*x+1],y


def outputs(reader,ids):
    return [reader.tokenizer.decode([v]).lstrip() for v in ids.tolist()]


def prompts(reader,rows):
    return reader.embed(reader.tokens([" "+r["query"] for r in rows]))


def names(reader,ids):
    words=outputs(reader,ids.flatten())
    return [words[i:i+2] for i in range(0,len(words),2)]


def training_rows():
    rng=random.Random(599)
    for s in boxes.scenes("train",4096):
        q,a,b=[rng.randrange(2) for _ in range(3)]
        x,y=boxes.facts(s,a,b,"inverse")
        yield dict(s,a=a,b=b,q=q,query=s["objects"][q],left=x,right=y,gold=q^a^b)


def label(choices,outputs):
    # Training sees the predicted token and the two available address slots only.
    index=[]
    for opts,pred in zip(choices,outputs,strict=True):
        index.append(opts.index(pred) if opts.count(pred)==1 else -1)
    return torch.tensor(index,device="cuda")


def distill(reader,m,out):
    rows=list(training_rows())
    writer=Values(reader,m)
    with torch.no_grad():
        start=time.perf_counter()
        a,_=writer.encode([r["left"] for r in rows],False)
        _,b=writer.encode([r["right"] for r in rows])
        owner=Return(reader,rows)
        answers=[]
        for i in range(0,len(a),64):
            x=a[i:i+64]
            y=b[i:i+64]
            query=torch.cat((owner.compact.io.begin.expand(len(x),-1,-1),owner.compact.render(x),
                             owner.compact.render(reader.embed(y.long())),owner.tail[i:i+64]),1)
            logits=reader.logits(query)
            answers.extend(reader.tokenizer.batch_decode(logits.argmax(-1)[:,None].tolist()))
        labels=label(names(reader,b[:,1::2]),answers)
        valid=labels>=0
        inputs=features(a[valid],reader.embed(b[valid].long()),prompts(reader,rows)[valid])
        elapsed=time.perf_counter()-start
    info=dict(n=len(rows),n_labels=int(valid.sum()),teacher_seconds=elapsed,coefficients={})
    start=time.perf_counter()
    target=labels[valid]
    for arm in FITS:
        order=torch.arange(len(target))
        if arm!="student":
            order=torch.randperm(len(target),generator=torch.Generator().manual_seed(int(arm[-3:])))
        w,loss=fit(inputs,target[order])
        y,p=follow(inputs,w)
        confidence=y.amax(1).mean().item()
        info["coefficients"][arm]=dict(values=w.tolist(),loss=loss,confidence=confidence)
    info["fit_seconds"]=time.perf_counter()-start
    info["teacher_correct"]=sum(v==r["names"][r["gold"]] for r,v in zip(rows,answers,strict=True))
    assert all(q.grad is None and not q.requires_grad for q in reader.net.parameters())
    save(out/"labels.json",dict(answers=answers,slots=labels.tolist()))
    save(out/"fit.json",info)
    print(info)


def fixed(query,x,y):
    active=[k for k in range(2) if x[2*k+1]==query]
    if len(active)!=1:
        return None
    names=[y[2*k+1] for k in range(2) if y[2*k]==x[2*active[0]]]
    return names[0] if len(names)==1 else None


def token_lists(reader,ids):
    x=outputs(reader,ids.flatten())
    return [x[i:i+4] for i in range(0,len(x),4)]


@torch.no_grad()
def first(reader,m,split,fresh,data,coefficients):
    sources,rows=schedule(split,fresh)
    search(reader,m,fresh,sources,rows)
    writer=Values(reader,m)
    soft,ids=writer.encode([s[1] for s in sources])
    a,keys=writer.encode([r["left"] for r in rows])
    refs=[r["refs"]["peak"] for r in rows]
    for r in rows:
        r["arms"]={}
    ret=Return(reader,rows)
    ret.answer("discrete",a,ids,refs)
    if split=="test":
        path=data/"exp_00598/001_recall"
        tag="new" if fresh else "known"
        old=load(path/(tag+"-rows.json"))
        sums=load(path/"results.json")[tag]
        assert checksum(soft)==sums["soft"] and checksum(ids)==sums["discrete"]
        for r,ref in zip(rows,old,strict=True):
            assert dict(r,arms=ref["arms"])==ref
            assert r["arms"]["discrete"]==ref["arms"]["discrete"]
    del soft
    first_hit=[t is not None for t in refs]
    # The literal alternative is used only for the two explicit fallback arms.
    ix=[t if t is not None else r["refs"]["literal"] for t,r in zip(refs,rows,strict=True)]
    b=ids[ix]
    attrs=token_lists(reader,keys)
    owners=token_lists(reader,b)
    for r,x,y,ok in zip(rows,attrs,owners,first_hit,strict=True):
        hard=fixed(r["query"],x,y)
        r["first"]=dict(teacher=r["arms"]["discrete"]["top"] if ok else None,
                        fixed=hard if ok else None,fixed_retry=hard)
        r["a_words"],r["b_words"]=x,y
        r["probabilities"]={}
    if coefficients is not None:
        hops=features(a,reader.embed(b.long()),prompts(reader,rows))
        for k,c in coefficients.items():
            w=torch.tensor(c["values"],device="cuda")
            chosen,path=follow(hops,w)
            answers,_=decide(chosen,b,path)
            for r,ok,name,prob in zip(rows,first_hit,outputs(reader,answers),chosen.tolist(),strict=True):
                r["probabilities"][k]=prob
                r["first"][k]=name if ok else None
                if k=="student":
                    r["first"]["student_retry"]=name
    for r,x,y,ok in zip(rows,attrs,owners,first_hit,strict=True):
        k=next((i for i in range(2) if x[i*2+1]==r["query"]),None)
        r["first"]["position"]=y[2*k+1] if ok and k is not None else None
        r["first"]["oracle"]=r["names"][r["gold"]]
    return rows,ret.compact.render(a),ret.compact.render(reader.embed(b.long()))
