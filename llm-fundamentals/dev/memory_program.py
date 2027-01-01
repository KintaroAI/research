"""F606. Two independent semantic choices, then a bounded query."""
from collections import defaultdict, Counter
import json
from pathlib import Path
import sys
import tempfile
import time

import torch

from continuous import Journal
from memory_choice_cases import dataset
from memory_fetch import digest
from memory_policy import choose
from memory_program_cases import histories,questions,setup,trials
from memory_program_scores import score
from memory_program_text import OUTPUTS,policy,literal
from memory_reader import Reader,START,END,save,load

SPEC=Path(__file__).resolve().parents[1]/"tasks/00594-memory-question-program.json"
DATA=Path(__file__).with_name("memory_paraphrases.json")
BATCH=48


@torch.no_grad()
def parse(reader, texts, arm="examples", pilot=False):
    """Only questions go into the model. Keep both presentations for auditing."""
    prompts, owners=[],[]
    for idx,text in enumerate(texts):
        for reverse in (False,True):
            for axis in (0,1):
                prompts.append(START+policy(text,axis,arm=="examples",reverse)+END)
                owners.append((idx,reverse,axis))
    tokens=reader.tokenizer(prompts,add_special_tokens=False)["input_ids"]
    bins=defaultdict(list)
    labels=list(OUTPUTS[0])+list(OUTPUTS[1])
    ids=[reader.single(k) for k in labels]
    assert len(set(ids))==5
    for i,x in enumerate(tokens):
        bins[len(x)].append(i)
    data=[[None]*4 for _ in texts]
    for width,items in sorted(bins.items()):
        for start in range(0,len(items),BATCH):
            sub=items[start:start+BATCH]
            x=torch.tensor([tokens[i] for i in sub],device="cuda")
            z=reader.logits(reader.embed(x))
            if pilot:
                direct=reader.net(input_ids=x,use_cache=False,logits_to_keep=1).logits[:,-1]
                torch.testing.assert_close(z,direct.float(),rtol=0,atol=0)
                assert all(reader.tokenizer.decode(tokens[i])==prompts[i] for i in sub)
            assert torch.isfinite(z).all()
            best=z.topk(2,dim=1)
            for j,logits,top,values in zip(sub,z[:,ids].tolist(),best.indices.tolist(),best.values.tolist(),strict=True):
                i,rev,axis=owners[j]
                options=OUTPUTS[axis]
                scores=logits[3:] if axis else logits[:3]
                winner=choose(list(options),scores)
                raw=reader.tokenizer.decode([top[0]]) if values[0]>values[1] else ""
                data[i][2*rev+axis]=dict(width=width,word=winner,scores=scores,raw=raw)
    results=[]
    for log in data:
        d=[]
        for left,right in (log[:2],log[2:]):
            t,p=left["word"],right["word"]
            d.append(OUTPUTS[0][t]+"-"+OUTPUTS[1][p] if t and p else None)
        results.append((d,log))
    return results


def execute(reader,root,target,pilot):
    target.mkdir(parents=True,exist_ok=False)
    records=dataset(root)
    t=time.monotonic()
    counts=setup(records) if pilot else Counter()
    cases=list(trials(records))
    items=sorted({c["item"] for c in cases})
    rows=list(questions(items,pilot))
    texts=[r["text"] for r in rows]
    assert len(texts)==len(set(texts))
    for r in rows:
        r["decisions"]=dict(literal=[literal(r["text"])]*2,oracle=[r["target"]]*2)
        r["model"]={}
    for arm in ("definitions","examples"):
        then=time.monotonic()
        decisions=parse(reader,texts,arm,pilot)
        for r,(d,log) in zip(rows,decisions,strict=True):
            r["decisions"][arm]=d
            r["model"][arm]=log
        print(arm,len(texts),time.monotonic()-then,flush=True)
    with Journal(root/"journal.jsonl",readonly=True) as store:
        runs=list(histories(store,records))
    stats=score(rows,cases,runs)
    for name,entries in [("rows",rows),("paths",runs)]:
        with (target/f"{name}.jsonl").open("x") as stream:
            for r in entries:
                stream.write(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")
    save(target/"scores.json",stats)
    save(target/"timing.json",dict(seconds=time.monotonic()-t,batch=BATCH,peak=torch.cuda.max_memory_allocated(),
            paraphrases=digest(DATA),**reader.info))
    if pilot:
        counts["identity"]=5
        counts["prompts"]=8*len(texts)
        assert choose(["First","Middle"], [1.,1.]) is None
        counts["negative"]+=1
        save(target/"preflight.json",dict(spec_sha256=digest(SPEC),observations=[
            dict(group=k,metric="errors",count=v,value=0) for k,v in counts.items()],
            paraphrases=digest(DATA),**reader.info))
    print(stats["language"]["examples"],stats["delta"],stats["cells"]["examples-valid"])


def main(stage,model,src,out):
    assert __debug__ and stage in ("pilot","run","verify")
    reader=Reader(model)
    assert all(not p.requires_grad for p in reader.net.parameters())
    src,out=Path(src),Path(out)
    if stage!="pilot":
        info=load(out/"pilot/preflight.json")
        assert info["spec_sha256"]==digest(SPEC) and info["paraphrases"]==digest(DATA)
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
            for name in ("scores.json","paths.jsonl","rows.jsonl"):
                assert digest(target/name)==digest(out/mode/name)
                print("Verified",mode,name,digest(target/name))


if __name__=="__main__":
    main(*sys.argv[1:])
