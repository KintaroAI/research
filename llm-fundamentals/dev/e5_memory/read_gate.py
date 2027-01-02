"""Write immutable event arrays and test original observations before fitting."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

from memory_fetch import REV as QWEN
from memory_reader import Reader
from .audit import require, save
from .campaign import Setup, verify
from .encode import Encoder, P
from .model import REV as E5
from .read_cases import events,grammar,unique,queries,validate,TASKS
from .read_path import configure,evaluate,scaffold
from .test_read import fixtures

SPLITS = ("train","pilot","test")


def write(e5,out,gate):
    encoder = Encoder(e5)
    then = time.perf_counter()
    people = set()
    info = {}
    for split,n,num in zip(SPLITS,(2688,60,384),(84,9,24)):
        recorded = events(split)
        ordered = unique(recorded)
        pairs = {tuple(sorted(grammar(e))) for e in ordered}
        require(people.isdisjoint(pairs) and len(pairs)==num, "name overlap")
        people.update(pairs)
        parts = []
        for event in ordered:
            item, = encoder.split(event,P)[1]
            parts.append(item)
        vec = np.concatenate([encoder.batch(parts[i:i+128]) for i in range(0,len(parts),128)])
        require(vec.shape==(n,768) and len(np.unique(vec,axis=0))==n
                and np.allclose(np.linalg.norm(vec,axis=1),1,atol=1e-5), "E5 coverage")
        addresses = {e:i for i,e in enumerate(ordered)}
        swap = [addresses[recorded[i^2]] for start in range(0,len(recorded),4)
                for i in (start,start+1)]
        base = [addresses[e] for i,e in enumerate(recorded) if i%4<2]
        require(all(grammar(ordered[a])==grammar(ordered[b])[::-1] for a,b in zip(base,swap)),
                "transfer order")
        distances = np.linalg.norm(vec[base]-vec[swap],axis=1)
        require(distances.min()>0,"collapsed reversal")
        np.save(out/(split+".npy"),vec)
        save(out/(split+"_events.json"),ordered)
        info[split] = dict(n=n, pairs=num, positions=sum(map(len,parts)),
                           minimum_swap=float(distances.min()),mean_swap=float(distances.mean()))
        gate.passed("archive",split,n)
        gate.passed("direction",split,len(swap))
    return dict(splits=info,seconds=time.perf_counter()-then,revision=E5)


def token_tables(reader,out,gate):
    arrays = {}
    for split in SPLITS:
        words = unique(events(split))
        ids = reader.tokens([s+"\n" for s in words])
        require(ids.shape==(len(words),8),"Qwen token coverage")
        arrays[split] = ids.cpu().numpy()
        np.save(out/(split+"_ids.npy"),arrays[split])
        if split=="train":
            scaffold(arrays[split])
            table = reader.embed(torch.unique(ids,sorted=True)).float().cpu().numpy()
            np.save(out/"table.npy",table)
            gate.passed("template","train",len(ids))
    return arrays["pilot"]


def check(e5,qwen,out,spec):
    configure()
    out.mkdir(parents=True,exist_ok=True)
    require(not list(out.iterdir()), "fresh setup directory")
    gate = Setup(out,spec)
    gate.passed("fixtures","owner",fixtures())
    archive = write(e5,out,gate)
    torch.cuda.empty_cache()
    reader = Reader(qwen)
    ids = token_tables(reader,out,gate)
    pilot = {}
    for task in TASKS:
        rows = list(queries("pilot",task))
        n = validate(rows,"pilot",task)
        gate.passed("suffix",task,n)
        gate.passed("grammar",task,n)
        pilot[task] = evaluate(reader,rows,ids,task)
        gate.passed("logits",task,n)
        gate.passed("empty",task,n)
    save(out/"pilot.json",pilot)
    eligible = [task for task in TASKS if pilot[task]["qualified"]]
    require("owner" in eligible, "stop at owner pilot")
    gate.passed("gold","owner",128)
    if "city" not in eligible:
        print("City pilot failed. All city downstream tests blocked.",flush=True)
    require(("city" in eligible)==pilot["city"]["qualified"],"city eligibility")
    gate.passed("eligible","city",512)
    gate.finish(files=sorted(f.name for f in out.iterdir()),archive=archive,
                tasks=eligible,reader=reader.info,peak_bytes=torch.cuda.max_memory_allocated())


def run(mode,e5,qwen,out,spec):
    if mode=="check":
        check(e5,qwen,out,spec)
    else:
        require(mode=="verify","unknown mode")
        proof = verify(out,spec)
        require(proof["archive"]["revision"]==E5 and proof["reader"]["revision"]==QWEN,
                "frozen models changed")


if __name__=="__main__":
    run(sys.argv[1], *map(Path,sys.argv[2:]))
