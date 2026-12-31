"""F600. Identical F599 router coefficients at variable width."""
import time

import torch
from torch.nn import functional as F

from memory_covariance import ORIGINAL,WORDS
from memory_panels import reference,truth,compact,records,winner,lookup
from memory_route import (training_rows,prompts,features,fit,follow,outputs,Values)
from memory_reader import START,END,load
from memory_boxes import question


def refit(reader,m,path):
    start = time.perf_counter()
    rows = list(training_rows())
    with torch.no_grad():
        writer = Values(reader,m)
        a,_ = writer.encode([r["left"] for r in rows],False)
        _,b = writer.encode([r["right"] for r in rows])
        labels = torch.tensor(load(path/"labels.json")["slots"],device="cuda")
        ok = labels>=0
        target = labels[ok]
        inputs = features(a[ok],reader.embed(b[ok].long()),prompts(reader,rows)[ok])
    fits = {}
    for k,initial in (("zero",0.),("positive",.1),("negative",-.1)):
        fits["initial_"+k] = [initial]*6
        w,loss = fit(inputs,target,initial=initial)
        fits[k] = w.tolist()
        if k=="zero":
            baseline = load(path/"fit.json")["coefficients"]["student"]
            assert fits[k]==baseline["values"] and loss==baseline["loss"]
            fits["reverse"] = (-w).tolist()
    for seed in (599,600,601):
        perm = torch.randperm(len(target),generator=torch.Generator().manual_seed(seed))
        w,_ = fit(inputs,target[perm],initial=.1)
        fits[f"shuffle{seed}"] = w.tolist()
    return fits,time.perf_counter()-start


def hops(a,b,q):
    one,two = [F.normalize(v.float().reshape(len(a),-1,2,v.shape[-1]),dim=-1) for v in (a,b)]
    query = F.normalize(q.float().reshape(len(a),-1),dim=-1)
    return torch.einsum("nf,nixf->nix",query,one),torch.einsum("nixf,njyf->nijxy",one,two)


def probability(inputs,coeff):
    # Same marginalization for every width. Record the conditional as well.
    one,two = inputs
    y,p = follow(inputs,coeff)
    transition = (two.flatten(3)@coeff[2:]).softmax(-1)
    assert torch.isfinite(y).all() and torch.allclose(y.sum(1),torch.ones_like(y[:,0]))
    return p,transition,y


def compare_binary():
    gen = torch.Generator().manual_seed(600)
    a,b,q,w = [torch.randn(*shape,generator=gen) for shape in ((37,4,24),(37,4,24),(37,1,24),(6,))]
    y,p = follow(features(a,b,q),w)
    u,_,v = probability(hops(a,b,q),w)
    assert torch.equal(y,v) and torch.equal(p,u)


def apply(rows,inputs,weights,words,arm):
    p,r,y = probability(inputs,torch.tensor(weights,device="cuda"))
    choices = y.tolist()
    for row,path,marginal,x in zip(rows,p.tolist(),choices,words,strict=True):
        j = winner(marginal)
        row["arms"][arm] = dict(p=path,y=marginal,words=x,answer=None if j is None else x[j])
    # Keep full attention maps on a fixed subset for the interactive report.
    if rows[0]["panel"]<8 and arm in ("zero","positive","soft_positive","shifted","initial_positive","reverse"):
        for row,matrix in zip(rows,r.tolist(),strict=True):
            if row["panel"]<8:
                row["arms"][arm]["attention"] = matrix
    # Access the correct first index only after all deployed decisions.
    first = [truth(row)[0] for row in rows]
    selected = r[torch.arange(len(r),device=r.device),first]
    for row,conditional in zip(rows,selected.tolist(),strict=True):
        row["arms"][arm]["r"] = conditional


def format_words(reader,ids):
    tokens = outputs(reader,ids.flatten())
    n = ids.shape[1]
    return [[tokens[j:j+2] for j in range(i,i+n,2)] for i in range(0,len(tokens),n)]


def represent(reader,writer,rows,k):
    # One encoding per pair. Query choices never reach the writer.
    left,right = zip(*(records(r) for r in rows[::k]))
    a,x = writer.encode(left)
    b,y = writer.encode(right)
    for i,(u,v) in enumerate(zip(format_words(reader,x),format_words(reader,y),strict=True)):
        for r in rows[i*k:(i+1)*k]:
            r["x"],r["y"] = u,v
            answer,position = lookup(r["query"],u,v)
            r["arms"]["fixed"] = dict(answer=answer)
            r["arms"]["position"] = dict(answer=position)
    return a,b,reader.embed(y.long())


def decode_names(reader,b):
    vocab = ORIGINAL[1]+WORDS[1]
    names = F.normalize(reader.embed(reader.tokens([" "+s for s in vocab])).squeeze(1).float(),dim=-1)
    # Score only the final answer. Neither attention stage sees this dictionary.
    scores = F.normalize(b[:,1::2].float(),dim=-1)@names.T
    best = scores.topk(2)
    assert (best.values[:,:,0]>best.values[:,:,1]).all()
    return [[vocab[i] for i in row] for row in best.indices[:,:,0].tolist()]


def ready(rows,names):
    n = total = positions = reference_hits = oracle = 0
    for i,r in enumerate(rows):
        x,y = reference(r)
        first,second,answer = truth(r)
        solved,pos = lookup(r["query"],x,y)
        assert first!=second
        positions += pos==answer
        reference_hits += solved==answer
        oracle += names[i][second]==answer
        for actual,target in zip(r["x"]+r["y"],x+y,strict=True):
            n += 2
            total += sum(v==w for v,w in zip(actual,target,strict=True))
    return dict(roles=total/n,reference=reference_hits,position=positions,oracle=oracle,n=len(rows))


def annotate(reader,a,b,rows,k,pilot):
    prefix = reader.tokens([START])
    punct = reader.tokens([[":","."][j%2] if j+1<2*k else ".\n" for j in range(2*k)]).flatten()
    assert len(punct)==2*k
    def insert(v):
        return torch.stack((v,reader.embed(punct).expand_as(v)),2).flatten(1,2)
    def oracle(values):
        words = []
        for x in values:
            words.append([reader.single((" " if j else "")+w)
                          for j,w in enumerate(word for pair in x for word in pair)])
        return reader.embed(torch.tensor(words,device="cuda"))
    for i in range(0,len(rows),64):
        batch = rows[i:i+64]
        prompts = [question(r["query"],False)+END for r in batch]
        if pilot:
            left,right = zip(*(reference(r) for r in batch))
            g,h = oracle(left),oracle(right)
        else:
            ix = torch.arange(i,i+len(batch),device="cuda")//k
            g,h = a[ix],b[ix]
        x = torch.cat((reader.embed(prefix).expand(len(batch),-1,-1),
                       insert(g),insert(h),reader.embed(reader.tokens(prompts))),1)
        if pilot:
            original = [START+compact(l)+compact(r)+q for l,r,q in zip(left,right,prompts,strict=True)]
            assert torch.equal(x,reader.embed(reader.tokens(original)))
        else:
            top = reader.logits(x).argmax(-1)
            predictions = reader.tokenizer.batch_decode(top[:,None].tolist())
            for r,value in zip(batch,predictions,strict=True):
                r["arms"]["teacher"] = dict(answer=value,positions=x.shape[1])


@torch.no_grad()
def measure(reader,m,rows,k,coeff):
    writer = Values(reader,m)
    a,b,hard = represent(reader,writer,rows,k)
    pilot = coeff is None
    annotate(reader,a,hard,rows,k,pilot)
    soft_names = [w for w in decode_names(reader,b) for _ in range(k)]
    stats = ready(rows,soft_names)
    if pilot:
        return stats
    shifted = b.clone()
    shifted[:,::2] = b[:,::2].roll(1,1)
    for start in range(0,len(rows),256):
        batch = rows[start:start+256]
        idx = torch.arange(start,start+len(batch),device="cuda")//k
        q = prompts(reader,batch)
        hard_names = [[name for color,name in r["y"]] for r in batch]
        x = a[idx]
        z = hops(x,hard[idx],q)
        for arm,w in coeff.items():
            apply(batch,z,w,hard_names,arm)
        names = soft_names[start:start+len(batch)]
        z = hops(x,b[idx],q)
        for arm in ("zero","positive"):
            apply(batch,z,coeff[arm],names,"soft_"+arm)
        apply(batch,hops(x,shifted[idx],q),coeff["positive"],names,"shifted")
    return stats
