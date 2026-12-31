"""F594 scores. Use a single reader and identical positions across fits."""
import json
from pathlib import Path
import time

import torch

import memory_boxes as boxes
import memory_metrics as mm
from memory_fetch import digest
from memory_reader import save,load
from memory_geometry import unit_vectors, compare, summarize, FIELDS
from memory_alignment import choices, OBJECTIVES, blocks, block_scores
from memory_transfer import Panel
from memory_objective import Events, ARMS, FORMS, literal_fresh
from memory_pool import Vocabulary,initialize,split


def restore(out):
    fit=load(out/"fit.json")
    assert digest(out/"weights.pt")==fit["checkpoint"]
    m,_=initialize()
    m.load_state_dict(torch.load(out/"weights.pt",map_location="cuda",weights_only=True))
    return m.eval()


def messages(e,m,hard=False):
    # Materialize the same slots separately for each record.
    return {name:e.v.select(m,e.ids[:,j],hard)[0].bfloat16()
            for j,name in enumerate(("left","right"))}


def inspect(e,m):
    evidence=[]
    for i,role in enumerate(("left","right")):
        texts=list(dict.fromkeys(e.texts[i::2]))
        x=e.v.encode(texts)
        vec,attn=e.v.select(m,x)
        attn=attn.tolist()
        for t,weights in zip(texts,attn):
            clauses=[]
            for sentence,w in zip(split(t),weights,strict=True):
                clauses.append(dict(words=sentence,p=[v[:len(sentence)] for v in w]))
            evidence.append(dict(role=role,source=t,clauses=clauses))
    return evidence


def lookup(reader,rows,m):
    scores,raw={},[]
    for role in ("left","right"):
        sources=sorted({r[role] for r in rows})
        tasks={k:[(s,*choices(s,role,k)) for s in sources] for k in OBJECTIVES}
        texts=sorted({s for task in tasks.values() for triple in task for s in triple})
        ids={s:i for i,s in enumerate(texts)}
        vocab=Vocabulary(reader,texts)
        v=vocab.select(m,vocab.encode(texts))[0].bfloat16().double().cpu()
        pairs=blocks(v)
        products=unit_vectors(v[:,0]*v[:,1]+v[:,2]*v[:,3])
        scores[role]={}
        for tag,triples in tasks.items():
            picks=torch.tensor([[ids[s] for s in triple] for triple in triples])
            fixed,best=block_scores(pairs,picks)
            product=compare(products,picks)
            # summarize also validates counterbalanced assignments.
            records=[dict(zip(FIELDS,triple),role=role,objective=tag,
                          fixed=f, best=b, product=p)
                     for triple,f,b,p in zip(triples,fixed,best,product,strict=True)]
            s=summarize(records,("fixed","best","product"))
            scores[role][tag]=s
            raw.extend(records)
    return scores,raw


def baseline(panel,compact,seed):
    out={}
    forms=(*FORMS,"reverse") if seed==590 else ("fresh",)
    for form in forms:
        d="reverse" if form=="reverse" else "forward"
        raw=literal_fresh(panel) if seed!=590 else panel.literal(d,True,"base" if d=="reverse" else form)
        out[form]=panel.forecast(raw,d,form+".text")
    out["compact"]=panel.forecast(panel.literal("forward",False,"compact"),"forward","compact.text")
    return out


def evaluate(compact,panel,seed,m):
    reader=compact.io.reader
    outcome,details={},{}
    for form in (FORMS if seed==590 else ("fresh",)):
        e=Events(panel.rows,form,compact.io)
        soft=messages(e,m)
        hard=messages(e,m,True)
        outcome[form]={"roles":e.attention(m,panel.rows)}
        details[form]=inspect(e,m)
        for version,inputs in (("soft",soft),("hard",hard)):
            x=panel.embedded(compact,inputs,"forward",False)
            tag=form+"."+version
            stats=panel.forecast(x,"forward",tag)
            stats["vs_text"]=mm.delta(panel.rows,tag,form+".text")
            outcome[form][version]=stats
            if form=="base":
                y=panel.embedded(compact,inputs,"reverse",True)
                outcome.setdefault("reverse",{})[version]=panel.forecast(y,"reverse","reverse."+version)
        if form=="verb_ab":
            for role in ("left","right"):
                x=panel.embedded(compact,soft,"forward",False,role)
                tag=form+"."+role
                stats=panel.forecast(x,"forward",tag)
                stats["gain"]=mm.delta(panel.rows,form+".soft",tag)
                outcome[form][role]=stats
    return outcome,details


def file(out,name,value,verify):
    dest=out/(name+".json")
    if verify:
        assert load(dest)==json.loads(json.dumps(value,allow_nan=False)),name
    else:
        save(dest,value)


@torch.no_grad()
def score(compact,folder,data,verify):
    then=time.perf_counter()
    reader=compact.io.reader
    assert reader.info["gpu"]==load(folder/"teacher"/"pilot.json")["gpu"]
    panels={seed:Panel(reader,"test",seed=seed) for seed in (590,594)}
    baseline_stats={s:baseline(panel,compact,s) for s,panel in panels.items()}
    original=load(data/"exp_00593/001_transfer/rows.json")
    for r,ref in zip(panels[590].rows,original,strict=True):
        for tag in FORMS:
            assert r["arms"][tag+".text"]==ref["arms"]["forward."+tag+".text"]
        assert r["arms"]["reverse.text"]==ref["arms"]["reverse.base.text"]
    file(folder,"reference",baseline_stats,verify)
    for arm in ARMS:
        print("Scoring",arm)
        path=folder/arm
        m=restore(path)
        results,details={},{}
        for seed,panel in panels.items():
            results[seed],details[seed]=evaluate(compact,panel,seed,m)
            file(path,f"rows-{seed}",panel.rows,verify)
        results["search"],raw=lookup(reader,panels[590].rows,m)
        for name,value in (("lookup",raw),("attention",details),("results",results)):
            file(path,name,value,verify)
    elapsed=time.perf_counter()-then
    if not verify:
        save(folder/"time.json",dict(seconds=elapsed,peak_bytes=torch.cuda.max_memory_allocated(),**reader.info))
    print("Replayed" if verify else "Recorded","three objectives on matched panels",elapsed)
