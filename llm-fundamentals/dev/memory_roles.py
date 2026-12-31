"""F602. Swap two people inside a single clause. Read the saved roles later."""
from pathlib import Path
from itertools import product
import json
import random
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

import memory_boxes as boxes
from memory_reader import Reader,load,save,START,END
from memory_fetch import digest
from memory_covariance import ORIGINAL,WORDS
from memory_pool import Vocabulary,weight
from memory_fingerprints import selector

SPEC = Path(__file__).resolve().parents[1]/"tasks/00590-memory-transfer-roles.json"


def cases(tag,pilot):
    fresh = tag=="new"
    rng = random.Random((1602 if fresh else 602)+(10000 if pilot else 0))
    obj,people,colors = WORDS if fresh else ORIGINAL
    pairs = boxes.partition(ORIGINAL[1],"pilot" if pilot else "test")
    seen = set()
    for panel in range(16 if pilot else 128):
        while True:
            a,b = rng.choice(pairs)
            color,item = rng.choice(colors),rng.choice(obj)
            key = (a,b,color,item)
            if key not in seen:
                seen.add(key)
                break
        names = [people[ORIGINAL[1].index(w)] for w in rng.sample([a,b],2)]
        for order,verb in product(range(2),repeat=2):
            x,y = names[::1-2*order]
            event = (f"{x} gave the {color} box to {y}." if not verb else
                     f"{x} received the {color} box from {y}.")
            assert item not in event[:-1].split()
            yield dict(panel=panel,order=order,verb=verb,x=x,y=y,event=event,color=color,item=item,arms={})


def reference(r):
    return [r["x"],r["y"]][::1-2*r["verb"]]


def measure(rows):
    assert len(rows)%4==0 and len(rows)>0
    assert all((r["panel"],r["order"],r["verb"])==(j//4,j//2%2,j%2) for j,r in enumerate(rows))
    for i,r in enumerate(rows):
        other = rows[i^2]
        assert sorted(r["event"][:-1].split())==sorted(other["event"][:-1].split())
        assert reference(r)==reference(other)[::-1] and r["arms"]["canonical"]==other["arms"]["canonical"]
    scores,solved = {},{}
    for arm in rows[0]["arms"]:
        ok = np.array([[answer==truth for answer,truth in zip(r["arms"][arm],reference(r),strict=True)]
                       for r in rows]).reshape(-1,2,2,2)
        panels = ok.all((1,2,3))
        solved[arm] = panels.astype(float)
        scores[arm] = dict(rows=int(ok.sum()),complete=int(panels.sum()),
                           by_role=ok.sum((0,1,2)).tolist(),by_verb=ok.sum((0,1,3)).tolist())
    assert scores["exact"]["rows"]==2*len(rows)
    assert scores["position"]["complete"]==scores["canonical"]["complete"]==0
    gains = {}
    for k in ("direct","mean","slot","soft"):
        diff = solved["record"]-solved[k]
        samples = np.random.default_rng(6020).choice(diff,(5000,len(diff))).mean(1)
        gains[k] = [float(diff.mean()),*np.quantile(samples,(.025,.975)).tolist()]
    return dict(scores=scores,gains=gains)


def top(v):
    values,indices = v.topk(2,dim=1)
    return torch.where(values[:,0]>values[:,1],indices[:,0],-1)


def fixtures():
    assert top(torch.tensor([[1.,1.],[4.,5.]])).tolist()==[-1,1]
    rows = list(cases("known",True))[:4]
    for r in rows:
        r["arms"] = {k:reference(r) for k in ("exact","record","soft","direct")}
        r["arms"].update(slot=reference(r)[::-1],canonical=["x"]*2,mean=["y"]*2,position=[r["x"],r["y"]])
    assert measure(rows)["scores"]["slot"]["rows"]==0
    try:
        measure(rows[:-1])
    except AssertionError:
        return 3
    raise AssertionError("accepted incomplete assignments")


def names(z,table,people):
    nearest = top(F.normalize(z.float(),dim=-1)@table.T)
    return [people[j] if j!=-1 else "" for j in nearest.tolist()]


def pooled(reader,writer,events,table,people):
    vocab = Vocabulary(reader,events)
    ids = vocab.encode(events)[:,0,:]
    assert (ids>=0).all()
    vals = vocab.values[1]
    scores = writer(vals)
    def vectors(x):
        p = weight(scores,x)
        return vals[x].mean(1),p@vals[x]
    mean,slots = vectors(ids)
    ordered,canon = vectors(ids.sort(-1).values)
    j = torch.arange(len(ids),device=ids.device)^2
    assert torch.equal(ordered,ordered[j]) and torch.equal(canon,canon[j])
    def changes(value):
        delta = (value-value[j]).abs().reshape(len(j),-1).amax(1)
        return dict(maximum=delta.max().item(),changed=int((delta>0).sum())//2,
                    changed_bf16=int((value.bfloat16()!=value[j].bfloat16()).flatten(1).any(1).sum())//2)
    info = dict(mean=changes(mean),first=changes(slots[:,0]),second=changes(slots[:,1]))
    answers = {k:names(vector,table,people) for k,vector in
               (("mean",mean),("slot",slots[:,1]),("canonical",ordered))}
    return answers,info


def predict(reader,inputs,table,people,soft):
    tokens = reader.tokens(inputs)
    answers,mixed = [],[]
    for i in range(0,len(inputs),64):
        part = tokens[i:i+64]
        emb = reader.embed(part)
        assert torch.equal(emb,reader.embed.weight[part])
        scores = reader.logits(emb)
        assert torch.isfinite(scores).all()
        ids = top(scores).tolist()
        answers.extend([reader.tokenizer.decode([j]) if j>=0 else "" for j in ids])
        if soft:
            summary = (scores.softmax(1)@reader.embed.weight.float()).bfloat16()
            mixed.extend(names(summary,table,people))
    return answers,mixed,int(tokens.shape[1])


@torch.no_grad()
def evaluate(reader,writer,rows):
    people = ORIGINAL[1]+WORDS[1]
    dictionary = F.normalize(reader.embed(reader.tokens(people)).squeeze(1).float(),dim=1)
    spaced = F.normalize(reader.embed(reader.tokens([" "+s for s in people])).squeeze(1).float(),dim=1)
    assert names(dictionary,dictionary,people)==names(spaced,spaced,people)==people
    events = [r["event"] for r in rows]
    words,changes = pooled(reader,writer,events,spaced,people)
    def ask(item,when):
        return f"Who had the {item} {when} the transfer? Reply with just the person's name."
    written = []
    lengths = []
    for role in ("before","after"):
        questions = [START+event+"\n"+ask("box",role)+END for event in events]
        answers,vectors,width = predict(reader,questions,dictionary,people,True)
        written.append((answers,vectors))
        lengths.append(width)
    # No object or late question is passed to the writer.
    for i,row in enumerate(rows):
        record = [side[0][i] for side in written]
        row["arms"] = dict(record=record,soft=[side[1][i] for side in written],
                           reuse=[record[1]]*2,position=[row["x"],row["y"]],direct=[])
        row["arms"].update({k:[values[i]]*2 for k,values in words.items()})
        x,verb,*_,y = row["event"][:-1].split()
        row["arms"]["exact"] = [x,y] if verb=="gave" else [y,x]
    for role in ("before","after"):
        texts = [START+r["event"]+f"\nThe {r['color']} box contains the {r['item']}.\n"+
                 ask(r["item"],role)+END for r in rows]
        answers,_,width = predict(reader,texts,dictionary,people,False)
        lengths.append(width)
        for r,answer in zip(rows,answers,strict=True):
            r["arms"]["direct"].append(answer)
    return dict(measure(rows),lengths=lengths,changes=changes)


def main(stage,model,folder,data):
    reader = Reader(model)
    m = selector(data)
    out = Path(folder)
    out.mkdir(exist_ok=True,parents=True)
    pilot = stage=="pilot"
    def write(key,obj):
        file = out/(key+".json")
        if stage=="verify":
            assert load(file)==json.loads(json.dumps(obj,allow_nan=False)),key
        else:
            save(file,obj)
    results = {}
    if not pilot:
        pre = load(out/"preflight.json")
        assert pre["gpu"]==reader.info["gpu"] and pre["spec_sha256"]==digest(SPEC)
    start = time.perf_counter()
    for tag in ("known","new"):
        rows = list(cases(tag,pilot))
        results[tag] = evaluate(reader,m,rows)
        print(tag,results[tag]["scores"]["record"],results[tag]["scores"]["direct"])
        write(("pilot-" if pilot else "")+tag,rows)
    if pilot:
        checks = [dict(group=g,metric=f,count=n,value=v) for g,f,n,v in [
            ("prompts","errors",512,0),("identity","errors",128,0),("exact","accuracy",256,1),
            ("shortcut","complete",32,0),("fixtures","errors",fixtures(),0)]]
        write("preflight",dict(observations=checks,results=results,spec_sha256=digest(SPEC),**reader.info))
    else:
        write("results",results)
        if stage=="run":
            write("time",dict(seconds=time.perf_counter()-start,peak_bytes=torch.cuda.max_memory_allocated(),
                              **reader.info))
    print("Finished",stage)


if __name__=="__main__":
    if sys.argv[1]=="test":
        print("Passed",fixtures(),"fixtures")
    else:
        main(*sys.argv[1:])
