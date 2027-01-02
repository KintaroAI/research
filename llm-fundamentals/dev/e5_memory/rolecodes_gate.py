"""F635. Store event codes once, check them independently and replay F627."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
import torch

from memory_reader import Reader
from . import codes_audit as independent
from .audit import load, save, require
from .bridge_run import prior_inputs
from .campaign import Setup, verify
from .codes import decode
from .codes_score import ALL, SIZE, book_bytes, books_at, compress
from .model import digest
from .read_cases import events, unique, queries, grammar, validate
from .read_eval import recall
from .read_fit import load_adapter
from .read_path import configure, evaluate
from .rolecodes_score import collisions


PIN = {"books.npz":"56cac84701838e0a08b6db62b0cde5f72a1d160fc277919baee5b3152aeadf9c",
       "summary.json":"5331c471f809671f5e1cb03355f9198fdbdfa9f678550098c257ba86e965d993",
       "audit.json":"1ccae9eb45d5e2528a26a031023b42a85d45489d0fc069f9d9a3630324e37593"}


def sources(prior, archive):
    info = prior_inputs(prior)
    require(all(digest(archive/k)==v for k,v in PIN.items()),"F634 archive changed")
    require(load(archive/"audit.json")["files"]["fit.json"]==digest(archive/"fit.json"),"fit")
    return info, books_at(archive)


def prepare(prior, out, books, gate):
    x = np.load(prior/"test.npy")
    require(x.shape==(384,768) and x.dtype==np.float32 and len(books)==3,"raw events")
    with ThreadPoolExecutor(max_workers=4) as pool:
        assignments = independent.assignments(x,books,pool)
    storage = {}
    for name in ALL:
        payload,kind = compress(x,name,books)
        path = out/(name+".npz")
        np.savez(path,**payload)
        data = independent.archive(path)
        count = independent.payload(name,data,x,assignments)
        ref, size = independent.decode(data,books)
        recovered = decode(data,kind,books)
        require(size==book_bytes(kind,books) and count==SIZE[name]*len(x),"size")
        require(recovered.shape==x.shape and recovered.dtype==np.float32 and
                np.array_equal(recovered,ref) and
                np.allclose(np.linalg.norm(recovered,axis=1),1,atol=1e-5),("decode",name))
        storage[name] = dict(payload=count,dictionary=size,width=SIZE[name],
                             decoded_sha256=sha256(recovered.tobytes()).hexdigest())
    gate.passed("codec","payloads",len(storage))
    gate.passed("codec","decoded",len(storage))
    return storage


def schedule(prior, gate):
    partitions = []
    for split,n in (("train",84),("pilot",9),("test",24)):
        records = unique(events(split))
        require(records==load(prior/(split+"_events.json")),split)
        names = {tuple(sorted(grammar(e))) for e in records}
        require(len(names)==n and all(not names.intersection(old) for old in partitions),split)
        partitions.append(names)
    rows = list(queries("test","owner"))
    validate(rows,"test","owner")
    for i,row in enumerate(rows):
        reverse = rows[i^4]
        require(sorted(row["event"][:-1].split())==sorted(reverse["event"][:-1].split())
                and row["gold"]!=reverse["gold"],"roles")
    n = len({tuple(sorted((r["address"]["Text"],r["address"]["ReverseText"]))) for r in rows})
    require(n==192 and len(records)==384,"event coverage")
    gate.passed("sources","pairs",len(names))
    gate.passed("sources","events",len(records))
    gate.passed("geometry","reversals",n)
    gate.passed("geometry","queries",len(rows))
    return rows


@torch.no_grad()
def check(prior, archive, qwen, out, spec):
    configure()
    out.mkdir(parents=True,exist_ok=True)
    require(not list(out.iterdir()),"fresh output required")
    info, books = sources(prior,archive)
    gate = Setup(out,spec)
    gate.passed("sources","books",len(books))
    storage = prepare(prior,out,books,gate)
    rows = schedule(prior,gate)
    reader = Reader(qwen)
    require(reader.info==info["reader"],"reader revision")
    model = load_adapter(prior,"cuda")
    soft,near,_ = recall(prior,model,"test")
    result = evaluate(reader,rows,np.load(prior/"test_ids.npy"),"owner",soft,near)
    del result["timing"]
    original = load(prior/"test.json")["owner"]
    del original["timing"]
    require(original==result,"F627 exact replay")
    scores = result["scores"]
    require([(scores[k]["rows"],scores[k]["panels"]) for k in
             ("Text","Soft","Empty","Reverse")]==[(1015,119),(1014,118),(0,0),(10,0)],"reference")
    for group in ("text","raw"):
        gate.passed("reference",group,len(rows))
    gate.passed("reference","panels",len(rows)//8)
    for group in ("empty","reversed"):
        gate.passed("damage",group,len(rows))
    raw = collisions(rows, independent.archive(out/"Raw.npz"),"Soft")
    require(raw["collisions"]==0 and raw["reversal_pairs"]==192,"raw collisions")
    gate.passed("codec","duplicate",len(rows))
    save(out/"reference.json",result)
    gate.finish([name+".npz" for name in ALL]+["reference.json"],storage=storage,
                books=PIN,reader=reader.info,prior=digest(prior/"test.json"))


if __name__=="__main__":
    prior,archive,qwen,out,spec = map(Path,sys.argv[2:])
    if sys.argv[1]=="check":
        check(prior,archive,qwen,out,spec)
    else:
        require(sys.argv[1]=="verify","command")
        sources(prior,archive)
        verify(out,spec)
