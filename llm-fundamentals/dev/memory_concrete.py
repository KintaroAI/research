"""F607. Solve a counterfactual case to express the intended lookup."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys
import tempfile
import time

import torch

from continuous import Journal
from handover_cases import CITIES,PEOPLE
from memory_choice_cases import dataset
from memory_concrete_scores import score
from memory_concrete_text import CONDITIONS, WORDS, OWNERS, codebook, interpret, question
from memory_fetch import digest
from memory_policy import choose
from memory_program import parse, BATCH
from memory_program_cases import setup, trials, histories
from memory_program_text import literal, validate, templates, TARGETS
from memory_reader import START,END, Reader,save,load

SPEC=Path(__file__).resolve().parents[1]/"tasks/00595-memory-concrete-queries.json"
DATA=Path(__file__).with_name("memory_novel607.json")


@torch.no_grad()
def ground(reader,queries,pilot=False):
    prompts=[START+question(text,item,assignment,rev)+END
             for text,item in queries for assignment,rev in CONDITIONS]
    ids=[reader.single(w) for w in WORDS]
    assert len(set(ids))==6
    seqs=reader.tokenizer(prompts,add_special_tokens=False)["input_ids"]
    buckets=defaultdict(list)
    for i,seq in enumerate(seqs):
        buckets[len(seq)].append(i)
    logs=[[None]*4 for _ in queries]
    for width,group in sorted(buckets.items()):
        for start in range(0,len(group),BATCH):
            pos=group[start:start+BATCH]
            x=torch.tensor([seqs[i] for i in pos],device="cuda")
            z=reader.logits(reader.embed(x))
            if pilot:
                assert all(reader.tokenizer.decode(seqs[i])==prompts[i] for i in pos)
                direct=reader.net(input_ids=x,use_cache=False,logits_to_keep=1).logits[:,-1]
                torch.testing.assert_close(direct.float(),z,rtol=0,atol=0)
            assert torch.isfinite(z).all()
            top=z.topk(2,dim=1)
            for i,scores,tid,v in zip(pos,z[:,ids].tolist(),top.indices.tolist(),top.values.tolist(),strict=True):
                raw=reader.tokenizer.decode([tid[0]]) if v[0]>v[1] else ""
                logs[i//4][i%4]=dict(width=width,scores=scores,word=choose(WORDS,scores),raw=raw)
    return [(interpret(row),row) for row in logs]


def preflight(counts):
    assert not (set(WORDS)&set(CITIES+PEOPLE))
    for i,rev in CONDITIONS:
        for k,t in enumerate(TARGETS):
            word=OWNERS[i][k//2][k%2]
            assert codebook(OWNERS[i])[word]==t and codebook(OWNERS[1-i])[word]!=t
            counts["identity"]+=1
    for k,t in enumerate(TARGETS):
        log=[]
        for i,rev in CONDITIONS:
            word=OWNERS[i][k//2][k%2]
            log.append(dict(scores=[int(v==word) for v in WORDS]))
        result=interpret(log)
        assert result["concrete"]==[t]*4 and t not in result["damaged"]
        counts["damaged"]+=1
        log[0]["scores"]=[1]*6
        assert interpret(log)["concrete"][0] is None
        counts["damaged"]+=1
    for pairs in (OWNERS[0][:2],(OWNERS[1][0],)*3):
        try:
            codebook(pairs)
        except ValueError:
            counts["damaged"]+=1
        else:
            raise AssertionError("invalid assignments accepted")


def bank(reader,name,phrases,items,cases,runs,pilot):
    validate(phrases,2 if pilot else 8)
    rows=[dict(bank=name,target=t,wording=i,item=item,text=q.format(item=item))
          for t in TARGETS for i,q in enumerate(phrases[t]) for item in items]
    texts=[r["text"] for r in rows]
    assert len(set(texts))==len(rows)
    baseline=parse(reader,texts,pilot=pilot)
    print("baseline",name,len(rows),flush=True)
    grounded=ground(reader,[(r["text"],r["item"]) for r in rows],pilot)
    for row,(a,b),(choices,log) in zip(rows,baseline,grounded,strict=True):
        row.update(model=dict(examples=b,concrete=log),
            decisions=dict(examples=a,oracle=[row["target"]]*2,literal=[literal(row["text"])]*2,**choices))
    metrics=score(rows,cases,runs)
    print(name,metrics["language"]["concrete"],metrics["delta"],flush=True)
    return rows,metrics


def execute(reader,src,out,pilot):
    start=time.monotonic()
    out.mkdir(parents=True,exist_ok=False)
    records=dataset(src)
    counts=setup(records) if pilot else Counter()
    if pilot:
        preflight(counts)
    cases=list(trials(records))
    with Journal(src/"journal.jsonl",readonly=True) as journal:
        runs=list(histories(journal,records))
    items=sorted({c["item"] for c in cases})
    banks={"pilot":templates(True)} if pilot else {"seen":templates(False),"fresh":load(DATA)}
    scores={}
    rows=[]
    for label,phrases in banks.items():
        part,scores[label]=bank(reader,label,phrases,items,cases,runs,pilot)
        rows.extend(part)
    for name,records in [("rows",rows),("paths",runs)]:
        with (out/f"{name}.jsonl").open("x") as f:
            for r in records:
                f.write(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")
    save(out/"scores.json",scores)
    save(out/"timing.json",dict(seconds=time.monotonic()-start,batch=BATCH,peak=torch.cuda.max_memory_allocated(),
                               bank=digest(DATA),**reader.info))
    if pilot:
        counts["prompts"]=4*len(rows)
        save(out/"preflight.json",dict(spec_sha256=digest(SPEC),observations=[
            dict(group=k,metric="errors",count=v,value=0) for k,v in counts.items()],bank=digest(DATA),**reader.info))


def main(stage,model,src,out):
    assert __debug__ and stage in ("pilot","run","verify")
    reader=Reader(model)
    assert all(not p.requires_grad for p in reader.net.parameters())
    src,out=Path(src),Path(out)
    if stage!="pilot":
        info=load(out/"pilot/preflight.json")
        assert info["spec_sha256"]==digest(SPEC) and info["bank"]==digest(DATA)
        assert all(info[k]==v for k,v in reader.info.items())
        entries={x["group"]:x for x in info["observations"]}
        spec=load(SPEC)
        for g in ("input","control","measurement"):
            for rule in spec[g]:
                e=entries[rule["group"]]
                assert e["count"]>=rule["min_count"] and e["value"]==0
    if stage!="verify":
        execute(reader,src/stage,out/stage,stage=="pilot")
        return
    with tempfile.TemporaryDirectory() as temp:
        for mode in ("pilot","run"):
            target=Path(temp)/mode
            execute(reader,src/mode,target,mode=="pilot")
            for filename in ("scores.json","paths.jsonl","rows.jsonl"):
                assert digest(target/filename)==digest(out/mode/filename)
                print("Verified",mode,filename,digest(target/filename))


if __name__=="__main__":
    main(*sys.argv[1:])
