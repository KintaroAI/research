"""F658 preflight. Qualify direct compression before testing crossed graph walks."""
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import numpy as np

from . import quant_keys
from .audit import load, require
from .campaign import Setup, verify as admitted
from .cap_gate import probes
from .cap_index import Index
from .cap_replay import rescore
from .deferred import query
from .graph_gate import inputs, reference, examples, disjoint
from .growth import exact
from .growth_walk import N
from .model import digest
from .walk_gate import PINS, checked, endpoint
from .walk_keys import frozen


PIN = "be30d28b2c7aee41febbe76ada07d8a72909d8d96f8bbee3d8cc762c078e3eb3"


def sources(prior,cap,deferred):
    files = checked(cap/"audit.json",PINS["Cheap"])["files"]
    for f in ("inserts.npy","snapshots.json","results.jsonl"):
        require(digest(cap/f)==files[f],("F639",f))
    for m in load(cap/"snapshots.json"):
        n = m["n"]
        if n in (1024,N):
            require(digest(cap/f"snapshot_{n}.bin")==m["sha256"] and
                    (n!=N or m["sha256"]==PIN),("F639 snapshot",n))
    old = checked(deferred/"audit.json",PINS["F652"])["files"]
    for f in ("records.json","Pending.npz","Deferred.npz"):
        name = "Cheap/original/"+f
        require(digest(deferred/name)==old[name],("F652",name))
    return inputs(prior),reference(prior)


def fixtures(out):
    # A row permutation must change the nearest ID even though the topology
    # stays put. The replacement bank must never modify the saved writer.
    rows = np.eye(768,dtype=np.float32)[:128].copy()
    shuffled = rows[::-1].copy()
    with TemporaryDirectory(dir=out) as root:
        for i,bank in enumerate((rows,shuffled)):
            path = Path(root)/f"small{i}.bin"
            with closing(Index(out,len(rows))) as writer:
                for j,v in enumerate(bank):
                    writer.add(j,v)
                writer.save(path)
            checksum = digest(path)
            ids = []
            for k,score in enumerate((rows,shuffled)):
                with frozen(out,path,bank,score) as (search,info):
                    ids.append(info["topology_digest"])
                    for j in (0,1,60,99):
                        (found,d,w),trace,_,_ = search(rows[j])
                        require(found[0]==(j if not k else 127-j) and d[0]==0.,"scoring keys")
                        rescore(score,rows[j],[(found,d,w)],[trace])
            require(ids[0]==ids[1] and digest(path)==checksum,"crossed link order")
            try:
                with frozen(out,path,bank[::-1].copy(),bank):
                    pass
            except (ValueError,RuntimeError):
                pass
            else:
                raise ValueError("incorrect construction data accepted")
            with closing(Index(out,129,path=path)) as writer:
                writer.add(128,np.eye(768,dtype=np.float32)[128])
                require(writer.audit(np.vstack((bank,np.eye(768,dtype=np.float32)[128])))
                        ["reachable"]==129,"writer continuation")


def early(out,x,keys,cues,panel,refs):
    first = examples(panel)
    wrong = disjoint(panel,first)
    n = 1024
    results = {}
    for name,table in (("Raw",x[:n]),("Q",keys[:n])):
        a,b,rotated,displaced = 0,0,0,0
        with closing(Index(out,N)) as tree:
            for j,v in enumerate(table):
                tree.add(j,v)
            for target,i in first.items():
                q = cues[i]
                flat = exact(table,q)["ranking"]
                if name=="Raw":
                    require(flat==refs[n,i]["Flat"]["ranking"],"raw first stage")
                (ids,d,w),trace,_,_ = query(tree,q,"Deferred")
                rescore(table,q,[(ids,d,w)],[trace])
                a += int(target in flat)
                b += int(target in ids)
                rotated += int(wrong[target] in flat)
                displaced += int(wrong[target] in ids)
        results[name] = dict(flat=a,graph=b,flat_displaced=rotated,graph_displaced=displaced)
    raw = results["Raw"]
    require(raw["flat"]>=.8*192 and raw["flat_displaced"]<=.05*192 and
            (raw["graph"],raw["graph_displaced"])==(186,2),"early reference")
    return results


def controls(prior,cap,deferred,out,cues,panel,refs):
    def counts(rank):
        groups = dict.fromkeys(("old","newer","two","three","four"),0)
        for p,ids in zip(panel,rank,strict=True):
            groups[p["group"]] += int(set(p["support"])<=set(ids))
        return groups
    old = load(deferred/"Cheap/original/records.json")
    with closing(Index(out,N,path=cap/f"snapshot_{N}.bin")) as tree:
        endpoint(tree,cues,deferred/"Cheap/original")
    exact_rows = [refs[N,i]["Flat"]["ranking"] for i in range(len(cues))]
    ranks = [r["Deferred"]["answer"]["ranking"] for r in old]
    visits = sum(r["Deferred"]["answer"]["reads"] for r in old)
    kept = sum(p["support"][0] in a and p["support"][0] in b
               for p,a,b in zip(panel,ranks,exact_rows,strict=True) if p["group"]=="old")
    require(counts(exact_rows)==dict(old=580,newer=146,two=13,three=1,four=0) and
            counts(ranks)==dict(old=559,newer=138,two=12,three=1,four=0) and kept==558 and
            visits==943340 and not any(r["Deferred"]["extra"]["rescues"] for r in old) and
            sum(k in exact_rows[i] for k,i in examples(panel).items())==171,"old reference")


def run(prior,cap,deferred,out,spec,stock,work,ref,codes):
    gate = Setup(out,spec)
    (x,cues,panel),refs = sources(prior,cap,deferred)
    probes(out,stock,gate)
    tests = load(out/"cap_build.json")["deferred"]
    for k in ("queries","policies","chain","cut","duplicate","bridge","tie"):
        gate.passed("policy",k,tests[k])
    fixtures(out)
    gate.passed("crossed","cells",4)
    quant_keys.previous(work,ref,codes)
    gate.passed("codec","previous",8439)
    keys = quant_keys.prepare(out,x)
    gate.passed("codec","stored",len(keys))
    gate.passed("codec","bytes",keys.shape[0]*388)
    initial = early(out,x,keys,cues,panel,refs)
    print("early",initial,flush=True)
    gate.passed("control","initial",192)
    controls(prior,cap,deferred,out,cues,panel,refs)
    gate.passed("control","endpoint",934)
    gate.passed("control","calls",943340)
    quant_keys.exhaustive(x,keys,cues,refs,out)
    gate.passed("flat","reference",len(cues))
    gate.finish(["cap.so","cap_build.json","cap_probe.json","keys.npy","nibble.npz",
                 "exact.json","codec.json"],initial=initial,raw=PIN,codec=quant_keys.PINS)


def verify(prior,cap,deferred,out,spec):
    gate = admitted(out,spec)
    sources(prior,cap,deferred)
    require(gate["raw"]==PIN and gate["codec"]==quant_keys.PINS,"baseline drift")
    return gate


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
