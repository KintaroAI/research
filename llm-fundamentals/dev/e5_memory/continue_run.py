"""F643. One pre-question prefix per record, multiple frozen question forms."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import torch
from memory_reader import Reader

from .audit import load,require,save
from .campaign import verify
from .continue_gate import FORMS,questions,sources
from .drift_path import read
from .model import digest
from .prefix_fit import initial_hash
from .prefix_model import compose,configure,fresh,snapshot
from .prefix_run import diagnose,heldout
from .read_cases import grammar
from .read_eval import recall
from .read_fit import load_adapter
from .read_path import evaluate
from .read_scores import measures,values


MODELS = ("start","previous","intact","damaged")
CONTROLS = ("damaged","intact_Fixed","intact_Unrelated","previous")


def metrics(rows):
    scores,panels = {},{}
    for arm in rows[0]["pred"]:
        detail = scores[arm] = measures(rows,"owner",arm)
        correct,panels[arm] = values(rows,"owner",arm)
        detail["role_by_verb"] = correct.reshape(128,2,2,2).sum((0,1)).T.tolist()
    clusters = defaultdict(list)
    for i,row in enumerate(rows[::8]):
        clusters[tuple(sorted(grammar(row["event"])))].append(i)
    require(len(clusters)==24 and len(rows)==1024,"test clusters")
    plan = np.random.default_rng(630).integers(0,24,(20000,24))
    pairs = {}
    for arm,y in panels.items():
        if arm=="intact":
            continue
        d = panels["intact"].astype(int)-y
        t = np.asarray([(len(keys),d[keys].sum()) for keys in clusters.values()])
        n,delta = t[plan].sum(1).T
        pairs[arm] = dict(gained=int((d>0).sum()),lost=int((d<0).sum()),
                          retained=int((y&panels["intact"]).sum()),
                          ci95_pp=np.quantile(100*delta/n,[.025,.975]).tolist())
    passed = (scores["intact"]["rows"]>=717 and
              2*pairs["Text"]["retained"]>=scores["Text"]["panels"] and
              all(pairs[k]["ci95_pp"][0]>0 for k in CONTROLS))
    return dict(scores=scores,pairs=pairs,passed=passed)


def read_slots(reader,rows,label,embedding):
    # drift_path.read deletes its temporary address. Preserve the common
    # Soft address used by interventions and all subsequent reads.
    arm = "transcription" if label=="Soft" else label
    result = read(reader,rows,arm,embedding)
    if arm!=label:
        for row in rows:
            for field in ("top","pred"):
                row[field][label] = row[field].pop(arm)
    return result


def interventions(rows):
    answers = {(r["address"]["Soft"],r["suffix"]):(r["pred"]["intact"],r["top"]["intact"])
               for r in rows}
    require(len(answers)==768,"prompt grid")
    for row in rows:
        for key in ("Reverse","Fixed","Unrelated"):
            k = "intact_"+key
            result = answers[row["address"][key],row["suffix"]]
            row["pred"][k],row["top"][k] = result


def frozen(reader,prior,prefix,out,fit):
    x,teacher = heldout(reader,prior)
    table = torch.as_tensor(np.load(prior/"table.npy"),device="cuda")
    scale = torch.as_tensor(np.load(prefix/"scale.npy"),device="cuda")
    records,diag = {},{}
    for arm in MODELS:
        net = fresh(prior).eval()
        require(initial_hash(net)==fit["intact"]["initial_sha256"],"initial checkpoint")
        if arm!="start":
            path = prefix/"intact.pt" if arm=="previous" else out/(arm+".pt")
            if arm!="previous":
                require(digest(path)==fit[arm]["sha256"],(arm,"checkpoint drift"))
            net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        slots = net(x)
        records[arm] = compose(reader,slots)[:,3:].contiguous()
        diag[arm] = diagnose(reader,slots,teacher,scale,table)
        require(records[arm].shape==(384,5,2048),"compressed prefix")
    records["Soft"] = recall(prior,load_adapter(prior,"cuda"),"test")[0]
    return records,diag


def reference(rows,prior,prefix):
    old = load(prefix/"test.json")["rows"]
    base = load(prior/"test.json")["owner"]["rows"]
    for i,(row,before,source) in enumerate(zip(rows,old,base,strict=True)):
        for field in ("top","pred"):
            require(all(row[field][k]==source[field][k] for k in ("Text","Empty","ReverseText","Soft"))
                    and row[field]["previous"]==before[field]["intact"]
                    and row[field]["start"]==before[field]["start"],("baseline replay",field,i))


@torch.no_grad()
def run(mode,qwen,prior,prefix,out,spec):
    configure()
    proof = verify(out,spec)
    sources(prior,prefix)
    fit = load(out/"fit.json")
    require(fit["spec_sha256"]==proof["spec_sha256"] and fit["train"]==proof["train"],"fit")
    reader = Reader(qwen)
    require(reader.info==proof["reader"],"frozen reader")
    before = snapshot(reader)
    records,diag = frozen(reader,prior,prefix,out,fit)
    ids = np.load(prior/"test_ids.npy")
    forms,unqualified = {},{}
    for form in FORMS:
        if form not in proof["forms"]:
            unqualified[form] = "pilot"
            continue
        data = evaluate(reader,questions("test",form),ids,"owner")
        if not data["qualified"]:
            unqualified[form] = data
            require(form=="secondary","main teacher ineligible")
            continue
        rows = data["rows"]
        timing = data["timing"]
        for label,embedding in records.items():
            timing[label] = read_slots(reader,rows,label,embedding)
        interventions(rows)
        if form=="primary":
            reference(rows,prior,prefix)
        item = forms[form] = dict(rows=rows,timing=timing,**metrics(rows))
        print(form,{a:(s["rows"],s["panels"]) for a,s in item["scores"].items()},item["passed"],flush=True)
    require(before==snapshot(reader),"reader changed")
    path = out/"test.json"
    require(mode in ("run","replay") and (mode=="replay")==path.exists(),"new evaluation")
    if mode=="run":
        save(path,dict(forms=forms,unqualified=unqualified,diagnostics=diag,
                       peak_bytes=torch.cuda.max_memory_allocated()))
    else:
        old = load(path)
        require(diag==old["diagnostics"] and forms.keys()==old["forms"].keys() and
                unqualified.keys()==old["unqualified"].keys(),"replay diagnostics")
        for name,item in forms.items():
            require(all(old["forms"][name][k]==item[k] for k in ("rows","scores","pairs","passed")),
                    (name,"replay mismatch"))
        save(out/"replay.json",dict(test_sha256=digest(path),identical=True,forms=list(forms)))


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
