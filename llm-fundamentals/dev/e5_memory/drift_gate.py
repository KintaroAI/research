"""F636. Verify immutable controls, the new language and actual headroom before learning."""
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from memory_reader import Reader

from .audit import require, save, load
from .campaign import Setup, verify
from .codes import encode
from .drift_cases import CELLS, events, unique, queries, validate, validate_events, grammar
from .drift_path import record, project, read, verify_reference, scores
from .encode import Encoder, P
from .model import digest
from .read_fit import load_adapter
from .read_path import configure, scaffold, evaluate
from .rolecodes_gate import sources


CHANGED = CELLS[1:]
F635 = dict(audit="8c6245b8217eff82e123bd072c0176393ecde21228b9ed11f466054d9e6ccaca",
            summary="22d87df7436349949e0b35b6238459ad4c15eca85d1b5cb6da57c0038009c9c0",
            qualification="ab97e28837a201b8e187f53f08cfd92e774139fb26020833cb0816fa29ea9f18")


def confirm(prior,codes,books):
    proof,_ = sources(prior,books)
    for name,value in F635.items():
        require(digest(codes/(name+".json"))==value,name)
    report = load(codes/"audit.json")
    for k,n in (("Raw",118),("Byte",114)):
        require(report["storage"][k]["file_sha256"]==digest(codes/(k+".npz"))
                and report["metrics"][k]["retained"]==n,"old codes")
    return proof["reader"]


def write(e5,out,gate):
    encoder = Encoder(e5)
    counts = {}
    splits = []
    names = {}
    for split in ("train","pilot","test"):
        cells = ("new",) if split=="train" else CHANGED
        counts[split] = 0
        for cell in cells:
            name = "train" if split=="train" else cell+"_"+split
            text = events(split,cell)
            n = validate_events(text,split,cell)
            items = unique(text)
            if cell=="new":
                pairs = {tuple(sorted(grammar(t))) for t in items}
                require(all(pairs.isdisjoint(s) for s in splits),"actor split leak")
                splits.append(pairs)
            parts = []
            for t in items:
                item, = encoder.split(t,P)[1]
                parts.append(item)
            x = np.concatenate([encoder.batch(parts[i:i+128]) for i in range(0,n,128)])
            require(x.shape==(n,768) and np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-5)
                    and len(np.unique(x,axis=0))==n,(name,"archive collapse"))
            np.save(out/(name+".npy"),x)
            if name=="new_test":
                np.savez(out/"new_byte.npz",**encode(x,"Byte",{}))
            counts[split]+=n
            names[name] = items
            save(out/(name+"_events.json"),items)
    require([len(s) for s in splits]==[84,9,24],"splits")
    gate.passed("train","rows",counts["train"])
    gate.passed("train","pairs",len(splits[0]))
    for split in ("pilot","test"):
        gate.passed("archives",split,counts[split])
    return names


def targets(reader,prior,out,items,gate):
    old = np.load(prior/"train_ids.npy")
    n = 0
    for name,text in items.items():
        seq = reader.tokens([t+"\n" for t in text])
        ids = seq.cpu().numpy()
        require(ids.shape==(len(text),8) and (ids[:,[2,4,7]]==[279,3745,624]).all(),name)
        np.save(out/(name+"_ids.npy"),ids)
        n+=len(text)
        if name=="train":
            scaffold(ids)
            require(all(len(set(ids[:,j]))==16 and set(ids[:,j]).isdisjoint(old[:,j])
                        for j in (0,6)),"name slots")
            table = reader.embed(torch.unique(seq,sorted=True)).float().cpu().numpy()
            np.save(out/"table.npy",table)
            gate.passed("train","counts",len(set(ids[:,0])))
            support = np.concatenate([old,ids])
        require(all(set(col)<=set(ref) for col,ref in zip(ids.T,support.T,strict=True)),
                (name,"unseen slot"))
    gate.passed("tokens","events",n)


def original(reader,prior,codes,out,model,table,train,gate):
    before = load(codes/"summary.json")["rows"]
    rows = list(queries("test","old"))
    validate(rows,"test","old")
    for kind in ("Raw","Byte"):
        x = record(prior,out,"old","test",kind=="Byte")
        soft,_ = project(reader,model,table,train,x)
        read(reader,rows,kind+"0",soft)
        verify_reference(rows,before,kind+"0",kind)
        gate.passed("reference","raw" if kind=="Raw" else "compact",len(rows))
    save(out/"old_replay.json",rows)
    gate.passed("sources","events",len(x))
    gate.passed("sources","controls",len(rows))


def pilots(reader,prior,out,model,table,train,gate):
    results = {}
    for cell in CHANGED:
        rows = list(queries("pilot",cell))
        validate(rows,"pilot",cell)
        ids = np.load(out/(cell+"_pilot_ids.npy"))
        result = evaluate(reader,rows,ids,"owner")
        if cell=="new":
            x = record(prior,out,cell,"pilot")
            soft,_ = project(reader,model,table,train,x)
            result["timing"]["Raw0"] = read(reader,rows,"Raw0",soft)
        result["scores"] = {k:scores(rows,k) for k in rows[0]["pred"]}
        results[cell] = result
        print(cell,"text and unadapted panels", {k:v["panels"] for k,v in result["scores"].items()})
    save(out/"pilot.json",results)
    for cell,result in results.items():
        require(result["qualified"],(cell,"text gate"))
        gate.passed("pilot",cell,len(result["rows"]))
    gate.passed("tokens","pilot",sum(len(r["rows"]) for r in results.values()))
    value = results["new"]["scores"]
    require(value["Text"]["panels"]-value["Raw0"]["panels"]>=4,"no new material")
    gate.passed("headroom","new",16)


@torch.no_grad()
def check(prior,codes,books,e5,qwen,out,spec):
    configure()
    out.mkdir(parents=True,exist_ok=True)
    require(not list(out.iterdir()),"fresh folder required")
    info = confirm(prior,codes,books)
    gate = Setup(out,spec)
    shutil.copyfile(codes/"Byte.npz",out/"old_byte.npz")
    items = write(e5,out,gate)
    torch.cuda.empty_cache()
    reader = Reader(qwen)
    require(reader.info==info,"reader")
    targets(reader,prior,out,items,gate)
    model = load_adapter(prior,"cuda")
    table = torch.as_tensor(np.load(prior/"table.npy"),device="cuda")
    train = np.load(prior/"train_ids.npy")
    original(reader,prior,codes,out,model,table,train,gate)
    pilots(reader,prior,out,model,table,train,gate)
    gate.finish(sorted(f.name for f in out.iterdir()),prior_sha256=digest(prior/"adapter.pt"),
                reader=reader.info,sources=F635,peak_bytes=torch.cuda.max_memory_allocated())


if __name__=="__main__":
    args = tuple(map(Path,sys.argv[2:]))
    if sys.argv[1]=="check":
        check(*args)
    else:
        require(sys.argv[1]=="verify","mode")
        confirm(*args[:3])
        verify(*args[-2:])
