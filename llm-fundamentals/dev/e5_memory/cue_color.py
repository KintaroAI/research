"""F667. Add exactly one predicted token to StrictRole on the F666 pairs."""
from collections import Counter
from pathlib import Path
import sys
import unittest

import numpy as np

from . import cue_absent,cue_index
from .audit import load,require,save
from .campaign import Setup,verify
from .graph_audit import digest


PIN = "ca6177d8952db027347a73fb270955daf78e6aee42cc7acf486f29960cfef06b"
ARMS = ("Color","Shift","Reverse","StrictRole","Rule4")


def sources(mixed,cues,confirm,absent):
    cue_absent.sources(mixed,cues,confirm)
    require(digest(absent/"audit.json")==PIN,"F666 audit")
    proof = load(absent/"audit.json")
    require(all(digest(absent/f)==h for f,h in proof["files"].items()),"F666 files")


def choose(person,known,color,words):
    """Only a name, a color and four pairs of frozen predictions."""
    require(len(words)==len(known)==4,"four candidates")
    return next((i for i in range(4) if known[i]==person and words[i]==color),-1)


def fixtures():
    known = ["Tom",None,"Tom","Tom"]
    words = ["red","white","white","white"]
    require(choose("Tom",known,"white",words)==2,"first match past wrong color and tie")
    require(choose("Tom",known,"red",words)==0,"shift")
    require(choose("Amy",known,"red",words)==-1,"missing person")
    require(choose("Tom",known,"blue",words)==-1,"missing color")
    return 4


class TestColor(unittest.TestCase):
    def test_controls(self):
        self.assertEqual(fixtures(),4)


def check(mixed,cues,confirm,absent,out,spec):
    out.mkdir(parents=True,exist_ok=True)
    require(not list(out.iterdir()),"fresh output")
    gate = Setup(out,spec)
    sources(mixed,cues,confirm,absent)
    questions = list(map(cue_index.parse,load(cues/"archive.json")["questions"]))
    colors = sorted({v[1] for v in questions})
    table = load(mixed/"bank.json")["tokens"]
    with np.load(mixed/"words.npz",allow_pickle=False) as z:
        truth,bank = z["Text"],z["Aligned"]
    events = load(mixed/"events.json")
    require(len(colors)==2 and truth.shape==bank.shape==(4096,8) and len(events)==4096,"bank")
    ids = {}
    for event,t in zip(events,truth[:,3],strict=True):
        word = event.split()[3]
        require(word in colors and table[str(t)]==" "+word and ids.setdefault(word,t)==t,
                "single-token color")
    require(set(ids)==set(colors) and len(set(ids.values()))==2,"cue vocabulary")
    predicted = [table[str(t)].strip() for t in bank[:,3]]
    gate.passed("color","records",len(predicted))
    gate.passed("color","colors",len(colors))
    earlier = load(absent/"inputs.json")
    choices = load(absent/"ranks.json")["choices"]
    primary,other = [],[]
    for p,j,r,pool,target,pos,neg,pair in cue_absent.cases(mixed,cues):
        name,color,role = questions[j]
        for top,row in zip((pos,neg),pair,strict=True):
            i = len(primary)
            require(row==earlier[i] and row[0]==name and role==r,"F666 pairing")
            control = cue_absent.choose(*row)
            require(all(choices[a][i]==control[a] for a in ("StrictRole","Rule4")),"F666 controls")
            primary.append([name,row[1],color,[predicted[pool[t]] for t in top]])
            other.append([row[2],colors[1-colors.index(color)],control["StrictRole"],control["Rule4"]])
    require(len(primary)==len(other)==len(earlier)==16384,"all pairs")
    for a in ("StrictRole","Rule4"):
        gate.passed("replay",a,len(primary))
    gate.passed("fixture","cases",fixtures())
    save(out/"inputs.json",primary)
    save(out/"controls.json",other)
    gate.finish(("inputs.json","controls.json"),absent=PIN)


def admission(out,spec):
    proof = verify(out,spec)
    require(proof["absent"]==PIN and set(proof["files"])=={"inputs.json","controls.json"},"gate")
    return dict(proof["files"],**{"qualification.json":digest(out/"qualification.json")})


def rank(mixed,cues,confirm,absent,out,spec):
    files = admission(out,spec)
    require(not (out/"ranks.json").exists(),"fresh decisions")
    rows = load(out/"inputs.json")
    choices = {a:[] for a in ARMS}
    choices["Color"] = [choose(*row) for row in rows]
    for (name,known,color,words),(opposite,shift,strict,rule) in zip(
            rows,load(out/"controls.json"),strict=True):
        choices["Shift"].append(choose(name,known,shift,words))
        choices["Reverse"].append(choose(name,opposite,color,words))
        choices["StrictRole"].append(strict)
        choices["Rule4"].append(rule)
    require(all(digest(out/k)==v for k,v in files.items()),"changed inputs")
    save(out/"ranks.json",dict(files=files,choices=choices))


def score(mixed,cues,confirm,absent,out,spec):
    files = admission(out,spec)
    sources(mixed,cues,confirm,absent)
    ranks = load(out/"ranks.json")
    choices = ranks["choices"]
    require(not (out/"summary.json").exists() and files==ranks["files"] and set(choices)==set(ARMS)
            and all(len(v)==16384 and all(type(t) is int and -1<=t<4 for t in v)
                    for v in choices.values()),"frozen choices")
    files["ranks.json"] = digest(out/"ranks.json")
    rows = load(mixed/"test.json")["rows"]
    scores = {a:dict.fromkeys(("address","correct","grounded","rejected"),0) for a in ARMS}
    paired = {a:set() for a in ARMS}
    for p,j,r,pool,target,pos,neg,pair in cue_absent.cases(mixed,cues):
        i = 2*(128*p+j)
        row = 2*pool[target]+r
        for a,v in choices.items():
            yes,no = v[i:i+2]
            address = yes>=0 and pos[yes]==target
            correct = yes>=0 and rows[2*pool[pos[yes]]+r]["pred"]["Aligned"]==rows[row]["gold"]
            scores[a]["address"] += int(address)
            scores[a]["correct"] += int(correct)
            scores[a]["grounded"] += int(address and correct)
            scores[a]["rejected"] += int(no<0)
            if address and correct and no<0:
                paired[a].add(row)
    for a,hits in paired.items():
        counts = Counter(i//8%512 for i in hits)
        solved = sorted(i for i,n in counts.items() if n==16)
        scores[a].update(joint=len(hits),panels=len(solved),solved=solved)
    main = paired["Color"]
    changes = {a:dict(gained=len(main-v),lost=len(v-main)) for a,v in paired.items() if a!="Color"}
    current = scores["Color"]
    decision = dict(quality=min(current["grounded"],current["rejected"])>=7373,
                    improvement=current["rejected"]-scores["StrictRole"]["rejected"]>=2458,
                    paired=all(len(main)>len(paired[a]) for a in ("Shift","Reverse")))
    require(all(digest(out/k)==v for k,v in files.items()),"changed inputs")
    save(out/"summary.json",dict(files=files,scores=scores,changes=changes,
                                 decision=decision,passed=all(decision.values())))
    print("F667",decision,{k:v["joint"] for k,v in scores.items()})


if __name__=="__main__":
    if len(sys.argv)!=8:
        sys.exit("usage: python -m e5_memory.cue_color check|rank|score MIXED CUES CONFIRM ABSENT OUT SPEC")
    {"check":check,"rank":rank,"score":score}[sys.argv[1]](*map(Path,sys.argv[2:]))
