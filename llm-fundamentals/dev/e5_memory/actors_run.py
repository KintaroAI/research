"""F650. Isolate the consequences of losing names, prepositions and verbs."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import torch
from memory_reader import Reader

from .actors_cases import ARMS,banks
from .audit import load,require,save
from .campaign import Setup,verify
from .drift_cases import CELLS,ORIGINAL,events,grammar,queries,validate
from .drift_path import controls,read,scores
from .graph_score import paired
from .lexical_run import contrast
from .model import digest
from .prefix_model import snapshot
from .read_cases import unique
from .read_path import configure
from .test_actors import fixtures

PIN = "e3e30b708c339f175ff8fd4bcb9d01bcfc4d18c1461cd668ada03037c0494aed"
ROLES = "c34de89d57555a7f1a7b0b7b8bbda9bad7deace05352c9a5f601d4bd8cbbfa4e"
CONTROL = {"Text":"Text","Open":"RawOpen","Swap":"RawSwap"}


def pin(cert):
    require(digest(cert/"audit.json")==PIN and digest(cert/"roles.json")==ROLES,"F647 archive")
    for k,h in load(cert/"audit.json")["files"].items():
        require(digest(cert/k)==h,("F647 data",k))
    return load(cert/"qualification.json")["reader"]


def prompts(c):
    rows = list(queries("test",c))
    validate(rows,"test",c)
    for r in rows:
        r.update(pred={},top={})
    return rows


def ask(reader,rows,arm,ids):
    # Use a transient key so neither Text nor Reverse deletes an original pointer.
    events = reader.embed(torch.as_tensor(ids,device="cuda"))
    duration = read(reader,rows,"Temporary",events)
    for r in rows:
        for k in ("pred","top"):
            r[k][arm] = r[k].pop("Temporary")
    controls(rows,arm)
    return duration


def decode(reader,ids):
    return [word.strip() for word in reader.tokenizer.batch_decode(ids[:,None].tolist())]


def words(reader,x,y):
    verb = decode(reader,x[:,1])
    sign = {"gave":1,"handed":1,"received":-1,"took":-1}
    prep = {"to":1,"from":-1}
    directions = [sign.get(w,0) for w in verb]
    suffix = [prep.get(w,0) for w in decode(reader,x[:,5])]
    actual = [sign[w] for w in decode(reader,y[:,1])]
    frequency = Counter(map(tuple,x))
    return dict(actors=int((x[:,[0,6]]==y[:,[0,6]]).all(1).sum()),
                direction=sum(a==b for a,b in zip(directions,actual,strict=True)),
                preposition=int((x[:,5]==y[:,5]).sum()),verb=int((x[:,1]==y[:,1]).sum()),
                inconsistent=sum(a==0 or a!=b for a,b in zip(directions,suffix,strict=True)),
                exact=int((x==y).all(1).sum()),collisions=sum(k*(k-1)//2 for k in frequency.values()))


def compare(rows,arm,ref,original):
    require(scores(rows,arm)==ref["scores"][original],(arm,"original score"))
    for row,expected in zip(rows,ref["rows"],strict=True):
        require(all(row[key][arm]==expected[key][original] for key in ("pred","top")),
                (arm,"original tops"))


def check(reader,prior,incoming,cert,out,spec):
    out.mkdir(exist_ok=True,parents=True)
    require(not list(out.iterdir()),"fresh directory")
    gate = Setup(out,spec)
    state = snapshot(reader)
    for k,v in fixtures().items():
        gate.passed("fixtures",k,v)
    old = load(cert/"test.json")["cells"]
    roles = load(cert/"roles.json")
    fixed = {}
    details = {}
    with np.load(cert/"words.npz",allow_pickle=False) as data:
        for cell in CELLS:
            truth = np.load(prior/"test_ids.npy" if cell=="old" else incoming/(cell+"_test_ids.npy"))
            target = unique(events("test",cell))
            require(np.array_equal(reader.tokens([s+"\n" for s in target]).cpu().numpy(),truth),"true event tokens")
            base = data[cell+"_RawOpen"]
            info = details[cell] = words(reader,base,truth)
            ref = roles[cell+"_Raw"]
            require(all(info[k]==ref[k] for k in ("actors","direction")),"role drift")
            fixed.update({cell+"_"+a:x for a,x in banks(base,truth).items()})
            gate.passed("records",cell,len(truth))
    np.savez(out/"banks.npz",**fixed)
    gate.passed("bank","banks",len(fixed))
    checks = {}
    with np.load(cert/"words.npz",allow_pickle=False) as data:
        for cell in CELLS:
            rows = prompts(cell)
            ref = old[cell]
            validate(ref["rows"],"test",cell)
            for arm,k in CONTROL.items():
                ids = data[cell+"_RawSwap"] if arm=="Swap" else fixed[cell+"_"+arm]
                ask(reader,rows,arm,ids)
                compare(rows,arm,ref,k)
                if arm!="Text":
                    for suffix in ("Fixed","Unrelated"):
                        compare(rows,arm+suffix,ref,k+suffix)
            checks[cell] = {a:scores(rows,a) for a in rows[0]["pred"]}
            require(checks[cell]["Text"]["panels"]>=119 and
                    all(checks[cell]["Open"+k]["panels"]==0 for k in ("Fixed","Unrelated")),
                    ("address controls",cell))
            validate(rows,"test",cell)
    for arm in CONTROL:
        gate.passed("replay",arm,4096)
    for key in ("Fixed","Unrelated"):
        gate.passed("address",key,8192)
    require([checks[c]["Open"]["panels"] for c in CELLS]==[119,11,99,84],"F647 panels")
    for k,n in (("both",details["names"]["actors"]),("verb",details["names"]["direction"]),
                ("wrong",roles["names_Raw"]["coverage"]["changed"]["questions"])):
        gate.passed("errors",k,n)
    require(snapshot(reader)==state,"frozen weights changed")
    gate.passed("bank","reader",1)
    gate.finish(["banks.npz"],cert_sha256=PIN,roles_sha256=ROLES,reader=reader.info,
                replay=checks,words=details)


def strata(rows,x,y):
    wrong = x[:,[0,6]]!=y[:,[0,6]]
    first,second = wrong[[r["address"]["Soft"] for r in rows]].T
    groups = dict(all=np.ones(len(rows),bool),wrong=first|second,first=first&~second,
                  second=~first&second,both=first&second,neither=~(first|second))
    order = np.array([r["order"] for r in rows])
    def split(m):
        return [int((m&(order==o)).sum()) for o in (0,1)]
    report = dict(counts={k:split(v) for k,v in groups.items()},opposite={})
    for a in ARMS:
        successes = np.array([r["pred"][a]==r["gold"] for r in rows])
        report["opposite"][a] = sum(r["pred"][a]==rows[i^1]["gold"] for i,r in enumerate(rows))
        for k,v in groups.items():
            report.setdefault(k,{})[a] = split(successes&v)
    return report


def measure(reader,cell,data,proof):
    def source(arm):
        return data[cell+"_"+arm]
    def pair(r):
        return " ".join(sorted(ORIGINAL.get(x,x) for x in grammar(r["event"])))
    rows = prompts(cell)
    sample = paired([dict(article=pair(r)) for r in rows[::8]],range(128),seed=641)
    timing,details = {},{}
    for a in ARMS:
        timing[a] = ask(reader,rows,a,source(a))
        details[a] = words(reader,source(a),source("Text"))
    validate(rows,"test",cell)
    report = {a:scores(rows,a) for a in rows[0]["pred"]}
    require(all(report[a]==proof["replay"][cell][a] for a in ("Open","Text")),"score change")
    effects = {a:contrast(rows,"Actors",rows,a,sample) for a in ARMS if a!="Actors"}
    counts = strata(rows,source("Open"),source("Text"))
    wrong = counts["wrong"]
    passed = (2*report["Actors"]["panels"]>=report["Text"]["panels"] and
              all(effects[a]["diff"]["ci95"][0]>0 for a in ("Open","Direction","Reverse","Disjoint","Flip"))
              and all(a>b for a,b in zip(wrong["Actors"],wrong["Open"],strict=True)))
    print(cell,{a:report[a]["panels"] for a in ARMS},"passed",passed,flush=True)
    return dict(rows=rows,scores=report,timing=timing,contrasts=effects,strata=counts,passed=passed,
                words=details)


@torch.no_grad()
def run(mode,prior,incoming,cert,qwen,out,spec):
    configure()
    info = pin(cert)
    if mode!="check":
        proof = verify(out,spec)
        require(proof["cert_sha256"]==PIN and proof["roles_sha256"]==ROLES and
                proof["reader"]==info,"qualification files")
        if mode=="verify":
            return
    reader = Reader(qwen)
    require(reader.info==info and not reader.net.training,"frozen reader")
    if mode=="check":
        return check(reader,prior,incoming,cert,out,spec)
    require(mode=="run" and not (out/"test.json").exists(),"new trial")
    state = snapshot(reader)
    with np.load(out/"banks.npz",allow_pickle=False) as data:
        cells = {c:measure(reader,c,data,proof) for c in CELLS}
    require(snapshot(reader)==state,"reader changed")
    verify(out,spec)
    save(out/"test.json",dict(cells=cells,passed=cells["names"]["passed"],
                              peak_bytes=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
