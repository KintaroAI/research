"""F666. CPU replay with a source-present and a source-absent shortlist per cue."""
from collections import Counter
from pathlib import Path
import sys
import unittest

import numpy as np
from . import cue_confirm, cue_index
from .audit import load, require, save
from .campaign import Setup, verify
from .graph_audit import digest
from .mixed_cases import grammar


PIN_CONFIRM = "71e6c3c6fb78b8ea461eaaf9fb5eac3fe8de36ac59371509a6d9b6b252ef7b26"
ARMS = ("StrictRole","Rule4","Confirm","Abstain","WrongRole","Text","E5")


def sources(mixed,cues,confirm):
    cue_confirm.sources(mixed,cues)
    require(digest(confirm/"audit.json")==PIN_CONFIRM,"F665 audit")
    old = load(confirm/"audit.json")
    require(old["cues_sha256"]==cue_confirm.PIN and
            all(digest(confirm/k)==v for k,v in old["files"].items()),"F665 artifacts")


def first(values,want):
    return values.index(want) if want in values else -1


def confirm_known(name,known):
    """The primary policy receives no other predictions, addresses or labels."""
    strict = first(known,name)
    return dict(StrictRole=strict,Confirm=max(0,strict))


def choose(name,known,opposite,rule,text):
    """Run the primary policy in isolation. Each control sees only its own signals."""
    v = confirm_known(name,known)
    v.update(Rule4=first(rule,True),Abstain=-1,WrongRole=first(opposite,name),
             Text=first(text,True),E5=0)
    return v


def remove(order,target,people):
    spare = next(i for i in reversed(order) if people[i].isdisjoint(people[target]))
    return [[i for i in order if i!=drop][:4] for drop in (spare,target)]


def fixtures():
    record = ["Amy",[None,"Amy","Amy","Max"],["Amy",None,None,None],
              [False,False,True,False],[False,True,False,False]]
    v = choose(*record)
    require(v["StrictRole"]==v["Confirm"]==v["Text"]==1,"first exact match past tie")
    require(v["WrongRole"]==v["E5"]==0 and v["Rule4"]==2,"role and color")
    record[1] = [None]*4
    v = choose(*record)
    require(v["StrictRole"]==v["Abstain"]==-1,"abstain")
    require(v["Confirm"]==0,"fallback")
    require(remove(list(range(6)),1,[{0},{0},{1},{2},{3},{0}])==
            [[0,1,2,3],[0,2,3,4]],"matched deletion")
    return 5


class Absent(unittest.TestCase):
    def test_controls(self):
        self.assertEqual(fixtures(),5)


def cases(mixed,cues):
    raw = load(cues/"archive.json")
    ranks = load(cues/"ranks.json")["rankings"]
    events = load(mixed/"events.json")
    rows = load(mixed/"test.json")["rows"]
    x = np.load(mixed/"x.npy",allow_pickle=False).astype(float)
    q = np.load(cues/"queries.npy",allow_pickle=False).astype(float)
    for p,pool in enumerate(raw["pools"]):
        people = [set(grammar(events[i])) for i in pool]
        order = np.argsort(-np.einsum("qd,kd->qk",q,x[pool]),axis=1,kind="stable")
        for j,question in enumerate(raw["questions"]):
            name,_,r = cue_index.parse(question)
            target, = ranks["Text"][p][j]
            positive,negative = remove(order[j].tolist(),target,people)
            require(positive==ranks["E5"][p][j] and target not in negative,(p,j,"removal"))
            inputs = []
            for ids in (positive,negative):
                def read(role):
                    return [rows[2*pool[i]+role]["pred"]["Aligned"] for i in ids]
                inputs.append([name,read(1-r),read(r),
                    [i in ranks["Aligned"][p][j] for i in ids],
                    [i in ranks["Text"][p][j] for i in ids]])
            yield p,j,r,pool,target,positive,negative,inputs


def check(mixed,cues,confirm,out,spec):
    out.mkdir(parents=True,exist_ok=True)
    require(not list(out.iterdir()),"fresh folder")
    setup = Setup(out,spec)
    sources(mixed,cues,confirm)
    prior = load(confirm/"ranks.json")["rankings"]
    inputs = []
    counts = Counter()
    for p,j,r,pool,target,positive,negative,pair in cases(mixed,cues):
        selected = choose(*pair[0])
        for arm in ("Confirm","StrictRole","Rule4"):
            pos = selected[arm]
            require(([] if pos<0 else [positive[pos]])==prior[arm][p][j],(arm,p,j))
            counts[arm] += 1
        inputs.extend(pair)
    require(len(inputs)==16384,"paired coverage")
    setup.passed("paired","pairs",len(inputs)//2)
    setup.passed("paired","conditions",len(inputs))
    for arm,n in counts.items():
        setup.passed("prior",arm,n)
    setup.passed("checks","cases",fixtures())
    save(out/"inputs.json",inputs)
    setup.finish(("inputs.json",),confirm=PIN_CONFIRM)


def admission(out,spec):
    proof = verify(out,spec)
    require(proof["confirm"]==PIN_CONFIRM and set(proof["files"])=={"inputs.json"},"qualification")
    return dict(proof["files"],**{"qualification.json":digest(out/"qualification.json")})


def rank(mixed,cues,confirm,out,spec):
    files = admission(out,spec)
    require(not (out/"ranks.json").exists(),"fresh decisions")
    choices = {a:[] for a in ARMS}
    for observation in load(out/"inputs.json"):
        for arm,pos in choose(*observation).items():
            choices[arm].append(pos)
    require(all(digest(out/k)==v for k,v in files.items()),"edited inputs")
    save(out/"ranks.json",dict(files=files,choices=choices))


def mistake(event,person,role):
    owners = grammar(event)
    if person not in owners:
        return "unknown"
    if person==owners[1-role]:
        return "color"
    return "role"


def score(mixed,cues,confirm,out,spec):
    files = admission(out,spec)
    sources(mixed,cues,confirm)
    frozen = load(out/"ranks.json")
    choices = frozen["choices"]
    require(not (out/"summary.json").exists() and files==frozen["files"] and
            set(choices)==set(ARMS) and all(len(v)==16384 and
            all(type(i) is int and -1<=i<4 for i in v) for v in choices.values()),"choices")
    files["ranks.json"] = digest(out/"ranks.json")
    events = load(mixed/"events.json")
    rows = load(mixed/"test.json")["rows"]
    totals = {a:dict.fromkeys(("address","correct","grounded","rejected","joint"),0) for a in ARMS}
    errors = {a:dict.fromkeys(("color","role","both","unknown"),0) for a in ARMS}
    counts = {a:Counter() for a in ARMS}
    inputs = load(out/"inputs.json")
    for p,j,r,pool,target,pos,neg,pair in cases(mixed,cues):
        offset = 2*(128*p+j)
        require(inputs[offset:offset+2]==pair,"changed observations")
        source = pool[target]
        row = 2*source+r
        expected = rows[row]["gold"]
        for a,v in choices.items():
            yes,no = v[offset:offset+2]
            located = yes>=0 and pos[yes]==target
            correct = yes>=0 and rows[2*pool[pos[yes]]+r]["pred"]["Aligned"]==expected
            total = totals[a]
            total["address"] += int(located)
            total["correct"] += int(correct)
            total["grounded"] += int(located and correct)
            total["rejected"] += int(no<0)
            if no<0 and located and correct:
                counts[a][row//8%512] += 1
                total["joint"] += 1
            if no>=0:
                event = events[pool[neg[no]]]
                reason = mistake(event,pair[0][0],r)
                if reason=="role" and event.split()[3]!=events[source].split()[3]:
                    reason = "both"
                errors[a][reason] += 1
    for a,total in totals.items():
        solved = sorted(i for i,n in counts[a].items() if n==16)
        total.update(solved=solved,panels=len(solved),errors=errors[a],
                     passed=min(total["grounded"],total["rejected"])>=7373)
    require(all(digest(out/k)==v for k,v in files.items()),"changed predictions")
    save(out/"summary.json",dict(files=files,scores=totals,passed=totals["StrictRole"]["passed"]))
    print("F666 paired",{a:v["joint"] for a,v in totals.items()})


if __name__=="__main__":
    modes = dict(check=check,rank=rank,score=score)
    if len(sys.argv)!=7 or sys.argv[1] not in modes:
        sys.exit("usage: python -m e5_memory.cue_absent check|rank|score MIXED CUES CONFIRM OUT SPEC")
    modes[sys.argv[1]](*map(Path,sys.argv[2:]))
