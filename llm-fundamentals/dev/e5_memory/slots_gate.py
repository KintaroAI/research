"""F659. Reproduce F645 exactly before changing slot allocation or the candidate sets."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from memory_eval import musique

from . import expand_audit as audit
from .audit import load, log, require
from .campaign import Setup, verify as admitted
from .expand_gate import sources
from .growth_gate import complete
from .links_rank import visible
from .model import digest

EXPAND = "8442b289ab05ee1c1a825d1bd65fcdc407b6abad23d0b6c9714f26f822e52c5b"


def archives(vectors,flat,root,links,expand):
    raw = sources(vectors,flat,root,links)
    require(digest(expand/"audit.json")==EXPAND,"F645 audit")
    old = load(expand/"audit.json")
    require(all(digest(expand/f)==h for f,h in old["files"].items()),"F645 inputs")
    return raw,old


def reference(raw,old,vectors,flat,links,expand):
    bank = np.load(vectors/"vectors.npy",mmap_mode="r",allow_pickle=False)
    index = load(vectors/"index.json")
    public = (r for r in log(flat) if r["dataset"]=="musique")
    work = load(expand/"work.json")
    rows = []
    for data in zip(log(raw),public,log(links/"ranks.jsonl"),log(expand/"ranks.jsonl"),
                    log(expand/"scores.jsonl"),work["cost"],strict=True):
        r,p,initial,rank,marks,bill = data
        outcome,_ = audit.replay(r,p,initial,index,bank,rank,marks,bill)
        rows.append(outcome)
    checks = audit.costs(work["cost"],work["timing_ns"])
    audit.same(checks,old["work"],"earlier charges")
    prior = old["groups"]
    require(len(rows)==2417 and len({r["case"] for r in rows})==2417 and
            sum(len(r["links"]) for r in rows)==3987 and
            prior["all"]["flags"]["entrant"]==467 and prior["4"]["flags"]["blocked"]==299 and
            [prior["primary"]["totals"][a]["all"] for a in ("Link","Follow","Parallel")]==
            [143,172,166] and old["decision"]["opportunities"]==44,"F645 decisions")
    hit = Counter()
    for r in rows:
        if len(r["gold"])>2:
            for k in ("Link","Follow","Parallel"):
                hit[k] += r["scores"][k]["all"]
    require(hit==Counter(Link=143,Follow=172,Parallel=166),"prior switch cases")
    for arm in ("Follow","Parallel"):
        a = checks[arm]
        require(a["windows"]==48320 and a["question_checks"]==a["anchor_checks"]==
                a["second_checks"]==42084 and a["second_reads"]==a["anchor_reads"]==2417,
                "candidate and body access")


def mapping(raw,rows,manifest):
    blocks,maps = manifest["blocks"],manifest["maps"]
    require(len(blocks)==302 and sorted(len(b["cases"]) for b in blocks)==[8]*301+[9] and
            sorted(i for b in blocks for i in b["cases"])==list(range(2417)),"pool coverage")
    count = Counter()
    collision = 0
    for i,(case,r,m) in enumerate(zip(musique.load(raw),rows,maps,strict=True)):
        b = blocks[m["block"]]
        q, = case.queries
        require(i in b["cases"] and m["case"]==r[0]==case.id and
                len(set(m["addresses"]))==len(r[2])==len(m["addresses"]) and
                all(0<j<=len(b["sources"]) for j in m["addresses"]),"pool identity")
        for text,j in zip(r[2],m["addresses"],strict=True):
            t,p = b["sources"][j-1]
            require(t in b["cases"] and rows[t][2][p-1]==text,"moved content")
        titles = [s.partition("\n")[0] for s in r[2]]
        collision += int(len(titles)>len(set(titles)))
        for target in (list(q.support),[m["addresses"][v-1] for v in q.support]):
            require(len(target)==len(set(target)) and complete(target,target) and all(
                    not complete(target[:k]+target[k+1:],target) for k in range(len(target))),
                    "support or drop control")
        count[len(q.support)] += 1
    require(count=={2:1252,3:760,4:405} and collision>0,"evidence sets")
    return collision


def check(vectors,flat,root,links,expand,out,spec):
    from .slots_rank import pools
    from .test_slots import fixtures
    out.mkdir(parents=True,exist_ok=True)
    require(not list(out.iterdir()),"fresh directory")
    g = Setup(out,spec)
    raw,old = archives(vectors,flat,root,links,expand)
    reference(raw,old,vectors,flat,links,expand)
    for k,n in dict(cases=2417,windows=48320,titles=42084,edges=3987,switches=44,
                    entrants=467,blocked=299).items():
        g.passed("previous",k,n)
    rows = list(visible(raw))
    manifest = pools(rows)
    collision = mapping(raw,rows,manifest)
    for k,n in dict(blocks=len(manifest["blocks"]),histories=len(rows),addresses=48315,
                    drop=2*len(rows),collisions=collision).items():
        if k=="addresses":
            require(n==sum(len(r[2]) for r in rows),"source coverage")
        g.passed("mapping",k,n)
    controls = fixtures()
    for k,n in controls.items():
        g.passed("fixture",k,n)
    g.finish(expand=EXPAND,fixtures=controls,collisions=collision)


def verify(vectors,flat,root,links,expand,out,spec):
    g = admitted(out,spec)
    require(g["expand"]==EXPAND,"F645 mismatch")
    archives(vectors,flat,root,links,expand)
    return g


if __name__=="__main__":
    check(*map(Path,sys.argv[1:]))
