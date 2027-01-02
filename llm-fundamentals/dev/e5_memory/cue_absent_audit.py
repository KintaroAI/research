"""F666. Recreate the matched archives and check all frozen selector choices on CPU."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from . import cue_audit as prior
from .audit import load,require,save
from .graph_audit import digest


ARMS = ("StrictRole","Rule4","Confirm","Abstain","WrongRole","Text","E5")
COUNT = 8192


def decisions(row):
    """A tie in the archived reader yields None and cannot match a cue name."""
    name,known,opposite,grammar,oracle = row
    first = known.index(name) if name in known else -1
    return dict(StrictRole=first,Confirm=max(first,0),Abstain=-1,E5=0,
                WrongRole=opposite.index(name) if name in opposite else -1,
                Rule4=grammar.index(True) if any(grammar) else -1,
                Text=oracle.index(True) if any(oracle) else -1)


def reason(event,key):
    name,color,asked = key
    actual,owners = event
    if name not in owners:
        return "unknown"
    if owners[1-asked]==name:
        require(color!=actual,"accepted an undeleted exact match")
        return "color"
    return "role" if color==actual else "both"


def batches(mixed,cues,confirm):
    """Recover the text address without any F666 choices or source labels."""
    truth = [prior.parse(s) for s in load(mixed/"events.json")]
    tokens = load(mixed/"bank.json")["tokens"]
    with np.load(mixed/"words.npz",allow_pickle=False) as z:
        grammar = [prior.parse("".join(tokens[str(t)] for t in row)) for row in z["Aligned"]]
    order = prior.archives()
    keys = sorted(prior.balance(order,truth),key=prior.question)
    require(load(cues/"archive.json")==dict(pools=order.tolist(),questions=list(map(prior.question,keys))),
            "F662 archive order")
    rows = load(mixed/"test.json")["rows"]
    require(len(rows)==COUNT and all(row["gold"]==truth[i//2][1][i%2] and
            row["role"]==i%2 for i,row in enumerate(rows)),"F656 labels or role order")
    predicted = [r["pred"]["Aligned"] for r in rows]
    x = prior.vectors(mixed/"x.npy",4096)
    q = prior.vectors(cues/"queries.npy",128).astype(float)
    original = load(cues/"ranks.json")["rankings"]
    before = load(confirm/"ranks.json")["rankings"]
    for p,pool in enumerate(order.tolist()):
        matches = {prior.cue(truth[t],r):t for t in pool for r in (0,1)}
        scores = np.einsum("qd,nd->qn",q,x[pool].astype(float))
        ranked = np.argsort(-scores,axis=1,kind="stable")
        require(ranked[:,:4].tolist()==original["E5"][p],(p,"F662 top four"))
        for j,key in enumerate(keys):
            name,color,r = key
            source = matches[key]
            actors = set(truth[source][1])
            ids = [pool[i] for i in ranked[j]]
            displaced = next(t for t in reversed(ids) if actors.isdisjoint(truth[t][1]))
            positive = [t for t in ids if t!=displaced]
            negative = [t for t in ids if t!=source]
            require(len(positive)==len(negative)==63 and len(set(positive)&set(negative))==62 and
                    positive[:4]==ids[:4] and source not in negative and
                    [pool[i] for i in original["Text"][p][j]]==[source],(p,j,"matched deletion"))
            for missing,top in enumerate((positive[:4],negative[:4])):
                known = [predicted[2*t+1-r] for t in top]
                guesses = [predicted[2*t+r] for t in top]
                rule = [prior.matches(grammar[t],key,"Aligned") for t in top]
                require(rule==[pool.index(t) in original["Aligned"][p][j] for t in top],
                        (p,j,"F662 grammar posting"))
                exposed = [name,known,guesses,rule,[t==source for t in top]]
                if not missing:
                    selected = decisions(exposed)
                    for arm in ("Confirm","StrictRole","Rule4"):
                        k = selected[arm]
                        expected = [pool.index(top[k])] if k>=0 else []
                        require(expected==before[arm][p][j],(p,j,arm,"F665 choice"))
                yield (2*source+r,missing,exposed,truth[source][1][r],
                       [reason(truth[t],key) for t in top] if missing else None)


def recount(records,inputs,choices):
    require(set(choices)==set(ARMS) and all(len(v)==2*COUNT for v in choices.values()) and
            len(inputs)==2*COUNT,"selection coverage")
    address,correct,reject = ({a:set() for a in ARMS} for _ in range(3))
    errors = {a:Counter() for a in ARMS}
    seen = set()
    for i,(record,prompt) in enumerate(zip(records,inputs,strict=True)):
        row,missing,visible,gold,causes = record
        require(visible==prompt and all(type(t) is bool for mask in prompt[3:] for t in mask)
                and missing==i%2 and (row,missing) not in seen,(i,"exposed names or pairing"))
        seen.add((row,missing))
        for arm,index in decisions(visible).items():
            v = choices[arm][i]
            require(type(v) is int and v==index,(arm,i,"selector"))
            if missing:
                if v<0:
                    reject[arm].add(row)
                else:
                    errors[arm][causes[v]] += 1
            elif v>=0:
                if visible[4][v]:
                    address[arm].add(row)
                if visible[2][v]==gold:
                    correct[arm].add(row)
    require(len(seen)==2*COUNT and {j for j,m in seen}==set(range(COUNT)),"positive/negative IDs")
    result = {}
    for a in ARMS:
        good = address[a]&correct[a]
        hits = good&reject[a]
        complete = prior.counts(hits)
        counts = {k:errors[a][k] for k in ("color","role","both","unknown")}
        require(sum(counts.values())+len(reject[a])==COUNT,(a,"false accepts"))
        result[a] = dict(address=len(address[a]),correct=len(correct[a]),grounded=len(good),
                         rejected=len(reject[a]),joint=len(hits),panels=complete["joint"],
                         solved=complete["solved"],errors=counts,
                         passed=min(len(good),len(reject[a]))>=7373)
    require(result["Text"]["address"]==8189 and result["E5"]["address"]==4357 and
            result["Text"]["rejected"]==result["Abstain"]["rejected"]==COUNT and
            result["Confirm"]["rejected"]==0,"shortlist and abstention controls")
    return result


def run(mixed,cues,confirm,out,spec):
    from .cue_absent import admission,sources

    sources(mixed,cues,confirm)
    files = dict(admission(out,spec))
    ranks = load(out/"ranks.json")
    require(ranks["files"]==files,"frozen evidence")
    files["ranks.json"] = digest(out/"ranks.json")
    summary = load(out/"summary.json")
    require(summary["files"]==files,"score evidence")
    files["summary.json"] = digest(out/"summary.json")
    result = recount(batches(mixed,cues,confirm),load(out/"inputs.json"),ranks["choices"])
    for arm,item in result.items():
        require(summary["scores"][arm]==item,(arm,"independent positive or negative scores"))
    passed = result["StrictRole"]["passed"]
    require(summary["passed"] is passed and all(digest(out/f)==v for f,v in files.items()),
            "changed decision or input")
    save(out/"audit.json",dict(files=files,scores=result,passed=passed,pairs=COUNT,
         mixed_sha256=digest(mixed/"audit.json"),cues_sha256=digest(cues/"audit.json"),
         confirm_sha256=digest(confirm/"audit.json")))
    print("F666 verified all pairs, grounded answers and abstentions",passed)


if __name__=="__main__":
    if len(sys.argv)!=6:
        sys.exit("usage: python -m e5_memory.cue_absent_audit MIXED CUES CONFIRM OUT SPEC")
    run(*map(Path,sys.argv[1:]))
