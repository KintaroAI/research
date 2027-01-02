"""F643. Require a usable teacher and a disposable training-only fit."""
from pathlib import Path
import sys

import numpy as np
import torch

from memory_reader import Reader
from .audit import require,save,load
from .bridge_path import replay_first
from .bridge_run import original,prior_inputs
from .campaign import Setup,verify
from .continue_model import TRAIN_SUFFIXES,cache_teacher,prefit
from .model import digest
from .prefix_audit import partitions
from .prefix_model import TRAIN,configure,snapshot
from .read_cases import queries,validate
from .read_eval import recall
from .read_fit import load_adapter
from .read_path import evaluate
from .test_read import fixtures


FORMS = ("primary","secondary","training")
FIRST = tuple(f"Who had the box {t} the transfer? Reply with just the person's name."
              for t in ("before","after"))
SECOND = tuple(f"Who owned the box at the {t}? Reply with just the person's name."
               for t in ("start","end"))
SUFFIXES = dict(primary=FIRST,secondary=SECOND,training=TRAIN_SUFFIXES)
PINS = {"fit":"eadeab255045eb85161fe2c2bc0789990548d864f9dfb2d5ae1391694dd7b122",
        "test":"4940f575e49cbc19b85813e0e822efa3ef0da0ebd32f2dd8eddbd5525c21247f",
        "audit":"697448ea6894562ce21b9fe9fca71b3d5ac50a8f42b7ef888f3759038ba4b28f"}


def sources(prior,prefix):
    original = prior_inputs(prior)
    for file,h in PINS.items():
        require(digest(prefix/(file+".json"))==h,("F630 reference",file))
    old = load(prefix/"fit.json")
    require(old["train"]=={k:digest(prior/k) for k in TRAIN} and
            digest(prefix/"intact.pt")==old["intact"]["sha256"] and
            digest(prefix/"scale.npy")==load(prefix/"audit.json")["sha256"]["scale"],
            "prior model drift")
    return original


def questions(split,form):
    rows = list(queries(split,"owner"))
    require(len({k for pair in SUFFIXES.values() for k in pair})==6,"different wordings")
    for r in rows:
        require(r["suffix"]==FIRST[r["role"]],"primary wording")
        r["suffix"] = SUFFIXES[form][r["role"]]
    validate(rows,split,"owner")
    return rows


def sample(gate,metric,name,n,ok):
    gate.rows.append(dict(metric=metric,group=name,value=int(ok),count=n))
    print(metric,name,n,bool(ok),flush=True)


def check(qwen,prior,prefix,out,spec):
    configure()
    out.mkdir(exist_ok=True,parents=True)
    require(not list(out.iterdir()),"empty study folder")
    gate = Setup(out,spec)
    reference = sources(prior,prefix)
    gate.passed("scores","cases",fixtures())
    for name,r in partitions(prior)[0].items():
        gate.passed("archive",name,r["pairs"])
    gate.passed("archive","prior",1)
    reader = Reader(qwen)
    require(reader.info==reference["reader"],"frozen reader")
    frozen = snapshot(reader)
    soft,_,_ = recall(prior,load_adapter(prior,"cuda"),"test")
    rows = load(prior/"test.json")["owner"]["rows"]
    replay_first(reader,rows,original(reader,prior,"test"),soft)
    for name in ("text","empty","soft"):
        gate.passed("reference",name,len(rows))
    pilot = {}
    ids = np.load(prior/"pilot_ids.npy")
    for form in FORMS:
        pilot[form] = evaluate(reader,questions("pilot",form),ids,"owner")
        if form!="secondary":
            sample(gate,"text",form,len(pilot[form]["rows"]),pilot[form]["qualified"])
    forms = [k for k in FORMS if pilot[k]["qualified"]]
    save(out/"pilot.json",pilot)
    teacher = cache_teacher(reader,prior,out)
    print("teacher",teacher,flush=True)
    sample(gate,"text","train",teacher["n"],teacher["passed"])
    sample(gate,"loss","roles",len(teacher["checks"]),all(c["reversed"]>0 for c in teacher["checks"]))
    probe = None
    if all(row["value"] for row in gate.rows):
        probe = prefit(reader,prior,out)
        print("probe",probe,flush=True)
        sample(gate,"probe","rows",64,probe["passed"])
    require(frozen==snapshot(reader),"frozen weights changed")
    gate.finish(files=("pilot.json","teacher.json","teacher.npy"),reader=reader.info,
                train={f:digest(prior/f) for f in TRAIN},prefix=digest(prefix/"fit.json"),
                suffix_ids=teacher["suffix_ids"],forms=forms,probe=probe,
                peak_bytes=torch.cuda.max_memory_allocated())


if __name__=="__main__":
    args = tuple(map(Path,sys.argv[2:]))
    if sys.argv[1]=="check":
        check(*args)
    else:
        require(sys.argv[1]=="verify","mode")
        sources(*args[1:3])
        verify(*args[-2:])
