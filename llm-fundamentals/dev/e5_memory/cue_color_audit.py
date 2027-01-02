"""F667. Verify the four visible colors and paired decisions from archived data."""
from pathlib import Path
import sys

import numpy as np

from . import cue_absent_audit as absent_audit
from . import cue_audit as prior
from .audit import load,require,save
from .graph_audit import digest


COUNT = 8192
ARMS = ("StrictRole","Rule4","Color","Shift","Reverse")


def shortlists(mixed,cues):
    """Recompute the fifth E5 neighbor to refill a shortlist after target deletion."""
    data = load(cues/"archive.json")
    old = load(cues/"ranks.json")["rankings"]
    truth = [prior.parse(event) for event in load(mixed/"events.json")]
    table = load(mixed/"bank.json")["tokens"]
    with np.load(mixed/"words.npz",allow_pickle=False) as z:
        rows,words = z["Aligned"],z["Text"]
    require(rows.shape==(4096,8),"word bank")
    originals = {int(token):table[str(token)].strip() for token in words[:,3]}
    require(len(originals)==2 and set(originals.values())==set(prior.COLORS) and
            all(originals[int(t)]==event[0] for t,event in zip(words[:,3],truth,strict=True)),
            "text color vocabulary")
    colors = [table[str(token)].strip() for token in rows[:,3]]
    x = prior.vectors(mixed/"x.npy",4096)
    queries = prior.vectors(cues/"queries.npy",128).astype(np.float64)
    for p,pool in enumerate(data["pools"]):
        dots = np.einsum("qd,nd->qn",queries,x[pool].astype(np.float64))
        for j,values in enumerate(dots):
            # Break equal scores by original local order, including any fifth-place tie.
            order = np.lexsort((np.arange(64),-values)).tolist()
            require(order[:4]==old["E5"][p][j],(p,j,"shortlist"))
            source, = old["Text"][p][j]
            event = truth[pool[source]]
            actors = set(event[1])
            spare = next(i for i in reversed(order) if actors.isdisjoint(truth[pool[i]][1]))
            require(spare not in order[:4],"present deletion")
            for missing,drop in enumerate((spare,source)):
                top = [i for i in order[:5] if i!=drop][:4]
                require(len(top)==4 and (not missing or source not in top),"refill")
                yield pool[source],missing,event,[pool[k] for k in top],[colors[pool[k]] for k in top]


def index(name,guesses,cue,colors):
    return next((i for i,(who,actual) in enumerate(zip(guesses,colors,strict=True))
                 if who==name and actual==cue),-1)


def recount(records,archive,inputs,controls,choices,old,prompts):
    require(set(choices)==set(ARMS) and len(inputs)==len(controls)==2*COUNT and
            all(len(v)==len(inputs) for v in choices.values()),"condition coverage")
    address,correct,rejected = ({a:set() for a in ARMS} for _ in range(3))
    seen = set()
    refills = 0
    for i,(record,lookup,shown,control) in enumerate(zip(records,archive,inputs,controls,strict=True)):
        row,missing,visible,gold,_ = record
        source,negative,event,ids,colors = lookup
        require(visible==prompts[i],(i,"F666 visible inputs"))
        name,known,opposite,_,oracle = visible
        require(row//2==source and negative==missing==i%2 and (row,missing) not in seen and
                oracle==[j==source for j in ids],"pair order or candidate addresses")
        seen.add((row,missing))
        key = prior.cue(event,row%2)
        require(key[0]==name and prior.question(key).split()[3]==key[1],"question contents")
        color = key[1]
        other = {"red":"white","white":"red"}[color]
        previous = absent_audit.decisions(visible)
        selected = {a:previous[a] for a in ("StrictRole","Rule4")}
        require(all(selected[k]==old[k][i] for k in selected),(i,"F666 control"))
        require(shown==[name,known,color,colors] and
                control==[opposite,other,selected["StrictRole"],selected["Rule4"]] and
                all(type(v) is int for v in control[2:]),(i,"changed visible data"))
        selected.update(Color=index(name,known,color,colors),Shift=index(name,known,other,colors),
                        Reverse=index(name,opposite,color,colors))
        if not missing:
            refills += int(any(oracle))
        for a,slot in selected.items():
            require(type(choices[a][i]) is int and choices[a][i]==slot,(i,a,"selection"))
            if missing:
                if slot<0:
                    rejected[a].add(row)
            elif slot>=0:
                if ids[slot]==source:
                    address[a].add(row)
                if opposite[slot]==gold:
                    correct[a].add(row)
    require(seen=={(i,m) for i in range(COUNT) for m in (0,1)} and refills==8189,
            "pair or fifth-candidate coverage")
    result,paired = {},{}
    for a in ARMS:
        grounded = address[a]&correct[a]
        joint = grounded&rejected[a]
        paired[a] = joint
        panels = prior.counts(joint)
        result[a] = dict(address=len(address[a]),correct=len(correct[a]),grounded=len(grounded),
                         rejected=len(rejected[a]),joint=len(joint),panels=panels["joint"],
                         solved=panels["solved"])
    changes = {a:dict(gained=len(paired["Color"]-w),lost=len(w-paired["Color"]))
               for a,w in paired.items() if a!="Color"}
    return result,changes


def decide(scores):
    color = scores["Color"]
    return dict(quality=min(color["grounded"],color["rejected"])>=7373,
                improvement=color["rejected"]-scores["StrictRole"]["rejected"]>=2458,
                paired=all(color["joint"]>scores[k]["joint"] for k in ("Shift","Reverse")))


def run(mixed,cues,confirm,absent,out,spec):
    from .cue_color import admission,sources
    sources(mixed,cues,confirm,absent)
    files = dict(admission(out,spec))
    ranks = load(out/"ranks.json")
    require(ranks["files"]==files,"rank source")
    files["ranks.json"] = digest(out/"ranks.json")
    summary = load(out/"summary.json")
    require(summary["files"]==files,"score evidence")
    files["summary.json"] = digest(out/"summary.json")
    records = absent_audit.batches(mixed,cues,confirm)
    scores,changes = recount(records,shortlists(mixed,cues),load(out/"inputs.json"),load(out/"controls.json"),
                     ranks["choices"],load(absent/"ranks.json")["choices"],load(absent/"inputs.json"))
    old = load(absent/"audit.json")["scores"]
    require(set(summary["scores"])==set(scores),"arm coverage")
    for a,values in scores.items():
        require(all(summary["scores"][a][k]==v for k,v in values.items()),(a,"score"))
        if a in ("StrictRole","Rule4"):
            require(all(old[a][k]==v for k,v in values.items()),(a,"old score"))
    decision = decide(scores)
    passed = all(decision.values())
    require(summary["changes"]==changes,"paired gains and losses")
    require(decision==summary["decision"] and summary["passed"] is passed and
            all(digest(out/f)==h for f,h in files.items()),"verdict or source drift")
    save(out/"audit.json",dict(files=files,scores=scores,changes=changes,decision=decision,passed=passed,
         pairs=COUNT,refilled=8189,mixed_sha256=digest(mixed/"audit.json"),
         cues_sha256=digest(cues/"audit.json"),confirm_sha256=digest(confirm/"audit.json"),
         absent_sha256=digest(absent/"audit.json")))
    print("F667 checked all shortlists, paired choices and decisions",decision,flush=True)


if __name__=="__main__":
    if len(sys.argv)!=7:
        sys.exit("usage: python -m e5_memory.cue_color_audit MIXED CUES CONFIRM ABSENT OUT SPEC")
    run(*map(Path,sys.argv[1:]))
