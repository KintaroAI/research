"""F645. Require F626 replay, intervention validity and complete evidence scoring."""
import json
from pathlib import Path
import sys

import numpy as np
from memory_eval import metrics, musique

from .audit import load, log, require
from .campaign import Setup, verify
from .flat import cache
from .links_audit import recount
from .links_gate import inputs, controls, swap
from .model import digest
from .test_expand import fixtures


PIN = "0a854ef73834253e4e6f48302aedaaddbd57b5cb2d293077d5499ad94dad36b5"


def sources(vectors,flat,root,links):
    raw = inputs(vectors,flat,root)
    require(digest(links/"audit.json")==PIN,"F626 audit")
    checks = load(links/"audit.json")["sha256"]
    for key,f in (("vectors",vectors/"vectors.npy"),("index",vectors/"index.json"),
                  ("ranks",links/"ranks.jsonl"),("summary",links/"summary.json")):
        require(digest(f)==checks[key],(key,"source changed"))
    return raw


def qualify(vectors,flat,root,links,out,spec):
    out.mkdir(exist_ok=True,parents=True)
    require(not list(out.iterdir()),"fresh experiment")
    gate = Setup(out,spec)
    raw = sources(vectors,flat,root,links)
    reference = (r for r in log(flat) if r["dataset"]=="musique")
    index = load(vectors/"index.json")
    bank = np.load(vectors/"vectors.npy",mmap_mode="r",allow_pickle=False)
    replay = recount(log(raw),log(links/"ranks.jsonl"),reference,index,bank)
    old = load(links/"audit.json")
    require(json.loads(json.dumps(replay))=={k:v for k,v in old.items() if k!="sha256"},
            "F626 independent replay")
    pair = replay["paired"]["Flat"]
    require(replay["totals"]["Flat"]["all"]==633 and replay["totals"]["Link"]["all"]==835
            and [pair[k] for k in ("gained","lost","changed_set")]==[209,7,467],"F626 switches")
    titles = sum(len(r["eligible"]) for r in log(links/"ranks.jsonl"))
    require(titles==42084 and replay["reads"]==48320 and replay["dependencies"]["edges"]==3987,
            "exposure and graph")
    for name,count in dict(evidence=replay["cases"],switches=pair["changed_set"],titles=titles,
                           windows=replay["reads"],edges=replay["dependencies"]["edges"]).items():
        gate.passed("replay",name,count)
    groups = {k:0 for k in (2,3,4)}
    for case in musique.load(raw):
        q, = case.queries
        correct = list(q.support)
        require(len(set(correct))==len(correct) and metrics.score(q,correct,{})["all"],case.id)
        for j in range(len(correct)):
            require(not metrics.score(q,correct[:j]+correct[j+1:],{})["all"],case.id)
        groups[len(correct)] += 1
    require(groups==replay["groups"]=={2:1252,3:760,4:405},"case counts")
    for k,n in groups.items():
        gate.passed("drop",("two","three","four")[k-2],n)
    swap(gate)
    checks = controls(cache(str(vectors)),root,gate)
    panels = fixtures()
    for k,n in panels.items():
        gate.passed("fixtures",k,n)
    gate.finish(reference=PIN,replay=replay,title_free=checks,panels=panels)


if __name__=="__main__":
    mode = sys.argv[1]
    args = tuple(map(Path,sys.argv[2:]))
    if mode=="check":
        qualify(*args)
    else:
        require(mode=="verify" and verify(*args[-2:])["reference"]==PIN,"gate")
        sources(*args[:4])
