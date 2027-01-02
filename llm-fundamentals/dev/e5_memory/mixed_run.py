"""F656. Evaluate frozen mixed-cast event banks with unrestricted Qwen answers."""
from pathlib import Path
import sys

import numpy as np
import torch
from memory_reader import Reader

from . import actors_run, mixed_bank, mixed_cases as cases, read_path, read_scores
from .audit import load, require, save
from .campaign import Setup, verify
from .prefix_model import snapshot
from .read_cases import BASIC


ARMS = ("Prior","Aligned","Deranged","Reversed","Swap","OracleNames")
CONTROLS = ("Prior","Deranged","Reversed","Swap","AlignedFixed","AlignedUnrelated")
COUNTS = dict(records=4096,disjoint=256,vocabulary=81,permuted=8192,distinct=4096,
              previous=384,prior=215,aligned=355)
FILES = ("bank.json","events.json","x.npy","words.npz","text.json")


def panels(rows,arm):
    """Each of 512 columns is one color and one ordered old/new pair of people."""
    return read_scores.values(rows,"owner",arm)[1].reshape(2,512)


def counts(rows,arm):
    ok = np.array([r["pred"][arm]==r["gold"] for r in rows])
    old = np.array([r["gold"] in cases.OLD for r in rows])
    require(int(old.sum())*2==len(rows),"cast balance")
    return dict(**read_scores.measures(rows,"owner",arm),
                ties=sum(r["pred"][arm] is None for r in rows),
                by_cast=[int((ok & m).sum()) for m in (old,~old)])


def score(rows,arm,text):
    good = panels(rows,arm)
    same = good.all(0)
    kept = good & text
    return dict(**counts(rows,arm),families=[counts(rows[i:i+4096],arm) for i in (0,4096)],
                joint=int(same.sum()),both_colors=int(same.reshape(2,256).all(0).sum()),
                solved=np.flatnonzero(same).tolist(),
                retained=[*kept.sum(1).tolist(),int(kept.all(0).sum())])


def samples():
    rng = np.random.default_rng(656)
    return tuple(rng.multinomial(16,np.full(16,1/16),20000) for _ in range(2))


def contrast(current,previous,draws):
    """Vary the two casts independently, keeping colors and wordings together."""
    a,b = draws
    d = current.astype(np.int64)-previous.astype(np.int64)
    by_pair = d.reshape(2,16,16).sum(0)
    effects = ((a@by_pair)*b).sum(1)/512
    out = dict(diff=dict(point=float(d.mean()),ci95=np.quantile(effects,[.025,.975]).tolist()))
    for field,mask in (("gained",d>0),("lost",d<0),("retained",current & previous)):
        ids = np.flatnonzero(mask).tolist()
        out[field] = len(ids)
        out[field+"_ids"] = ids
    return out


def decision(scores,words,effects):
    aligned,text = scores["Aligned"],scores["Text"]
    transfer = (all(10*r["rows"]>=7*r["n"] for r in aligned["families"]) and
                all(2*k>=r["panels"] for k,r in zip(aligned["retained"][:2],text["families"],strict=True))
                and 2*aligned["retained"][2]>=text["joint"])
    improved = (words["Aligned"]["actors"]>words["Prior"]["actors"] and
                all(effects[k]["diff"]["ci95"][0]>0 for k in CONTROLS))
    return dict(transfer=transfer,improved=improved,passed=transfer and improved)


def fixtures():
    controls = cases.fixtures()
    _,_,ids = read_path.best(torch.tensor([[1.,1.,-1.],[2.,3.,1.]]))
    require(ids.tolist()==[-1,1],"tie handling")
    # Both families solve half the panels but the sets are disjoint.
    rows = cases.queries()
    for r in rows:
        i = r["panel"]
        solved = (i//512)==((i%512)//256)
        r["pred"] = dict(Text=r["gold"],mock=r["gold"] if solved else None)
    flags = panels(rows,"Text")
    sample = score(rows,"mock",flags)
    require(sample["panels"]==512 and sample["joint"]==sample["both_colors"]==0 and
            sample["retained"]==[256,256,0] and sample["ties"]==4096,"joint identities")
    effect = contrast(flags.all(0),panels(rows,"mock").all(0),samples())
    require(effect["gained"]==512 and effect["diff"]["ci95"]==[1.,1.],"two-cast weights")
    return controls


def replay(reader,cert,identity):
    result = {}
    for arm,folder in (("Prior",cert),("Aligned",identity)):
        rows = actors_run.prompts("names")
        with np.load(folder/"words.npz",allow_pickle=False) as bank:
            ids = bank["names_RawPool"]
        timing = actors_run.ask(reader,rows,arm,ids)
        ref = load(folder/"test.json")["cells"]["names"]
        for suffix in ("","Fixed","Unrelated"):
            actors_run.compare(rows,arm+suffix,ref,"RawPool"+suffix)
        require(len(rows)==1024 and timing["positions"]==32,"original replay")
        result[arm] = dict(rows=len(rows),timing=timing)
    return result


def eligibility(rows):
    """Apply the F627 controls to each family, and require the same joint panels."""
    tests = {}
    for name,family in (("original",rows[:4096]),("incoming",rows[4096:])):
        stats = {arm:counts(family,arm) for arm in BASIC}
        t,e = stats["Text"],stats["Empty"]
        same = all(all(r[k]["ReverseText"]==family[i^4][k]["Text"] for k in ("pred","top"))
                   for i,r in enumerate(family))
        empty = e["panels"]==0 and e["rows"]<=2048
        passed = (t["rows"]>=3482 and min(t["role"]+t["verb"]+t["by_cast"])>=1536 and
                  t["reversal_pairs"]>=1434 and t["panels"]>=256)
        tests[name] = dict(scores=stats,reverse=same,empty=empty,passed=passed)
    tests["joint"] = int(panels(rows,"Text").all(0).sum())
    return tests


def check(reader,cert,identity,out,spec,bank):
    require(not any((out/f).exists() for f in ("qualification.json","text.json","test.json")),
            "fresh Qwen preflight")
    frozen = snapshot(reader)
    gate = Setup(out,spec)
    fixtures()
    for key,n in COUNTS.items():
        require(bank["checks"][key]==n,("bank",key))
        gate.passed("previous" if key in ("previous","prior","aligned") else "bank",key,n)
    earlier = replay(reader,cert,identity)
    for key,n in (("Prior",1024),("Aligned",1024),("Fixed",2048),("Unrelated",2048)):
        gate.passed("replay",key,n)
    rows = cases.queries()
    require(cases.validate(rows)==8192 and set(r["gold"] for r in rows)==set(cases.OLD+cases.NEW),
            "request schedule or name coverage")
    for key,n in (("addresses",8192),("tie",1),("joint",1)):
        gate.passed("fixtures",key,n)
    with np.load(out/"words.npz",allow_pickle=False) as words:
        ids = words["Text"]
    require(np.array_equal(reader.tokens([s+"\n" for s in cases.events()]).cpu().numpy(),ids),
            "text IDs")
    # read_path evaluates all 8192 direct prompts, token seams and single-token answers.
    result = read_path.evaluate(reader,rows,ids,"owner")
    checks = eligibility(rows)
    result["eligibility"] = checks
    save(out/"text.json",result)
    require(result["timing"]["Text"]["positions"]==result["timing"]["ReverseText"]["positions"]==32
            and result["timing"]["Empty"]["positions"]==24 and snapshot(reader)==frozen,
            "reader layout or weights")
    for key,n in (("logits",8192),("positions",32),("names",32),("frozen",1)):
        gate.passed("reader",key,n)
    def observed(metric,group,n,ok):
        gate.rows.append(dict(metric=metric,group=group,count=n,value=int(ok)))
    for key in ("original","incoming"):
        observed("positive",key,4096,checks[key]["passed"])
    observed("positive","joint",512,checks["joint"]>=256)
    for key,field in (("Empty","empty"),("ReverseText","reverse")):
        observed("shortcut",key,8192,all(checks[k][field] for k in ("original","incoming")))
    mixed_bank.verify(out,spec)
    gate.finish(FILES,reader=reader.info,pins=bank["pins"],checks=bank["checks"],replay=earlier,
                eligibility=checks)


def measures(reader,banks):
    truth = banks["Text"]
    first_old = (np.arange(cases.N)&2)==0
    report = {}
    for name,ids in banks.items():
        item = actors_run.words(reader,ids,truth)
        for key,pos,old in (("first",0,first_old),("second",6,~first_old)):
            correct = ids[:,pos]==truth[:,pos]
            item[key] = [int((correct&m).sum()) for m in (old,~old)]
        report[name] = item
    return report


def consistency(rows,banks):
    """All collisions, including calls repeated across arms, must give identical top two."""
    shared = {}
    counts = {}
    def visit(arm,ids,source):
        keys = set()
        for r in rows:
            index = r["address"][source]
            payload = None if index is None else ids[index].tobytes()
            key = (payload,r["suffix"])
            keys.add(key)
            output = r["pred"][arm],r["top"][arm]
            require(shared.setdefault(key,output)==output,(arm,"duplicate prompt drift"))
        counts[arm] = len(keys)
    for arm in BASIC:
        visit(arm,banks["Text"],arm)
    for arm in ARMS:
        for suffix in ("","Fixed","Unrelated"):
            visit(arm+suffix,banks[arm],suffix or "Soft")
    return counts


def test(reader,out,spec,bank):
    require(not (out/"test.json").exists(),"fresh main readout")
    proof = verify(out,spec)
    require(proof["reader"]==reader.info and proof["pins"]==bank["pins"] and
            proof["checks"]==bank["checks"],"admission changed")
    frozen = snapshot(reader)
    text = load(out/"text.json")
    rows = text["rows"]
    cases.validate(rows)
    require(text["qualified"] and eligibility(rows)==proof["eligibility"],"text eligibility")
    with np.load(out/"words.npz",allow_pickle=False) as data:
        banks = dict(data)
    require(set(banks)=={"Text","Small",*ARMS},"bank coverage")
    timing = dict(text["timing"])
    for name in ARMS:
        timing[name] = actors_run.ask(reader,rows,name,banks[name])
        require(timing[name]["positions"]==32,"owner prompt length")
    require(snapshot(reader)==frozen,"frozen reader")
    cases.validate(rows)
    prompts = consistency(rows,banks)
    words = measures(reader,banks)
    flags = {a:panels(rows,a) for a in rows[0]["pred"]}
    scores = {a:score(rows,a,flags["Text"]) for a in flags}
    draws = samples()
    effects = {k:contrast(flags["Aligned"].all(0),flags[k].all(0),draws)
               for k in (*CONTROLS,"Text","OracleNames")}
    verdict = decision(scores,words,effects)
    verify(out,spec)
    save(out/"test.json",dict(rows=rows,scores=scores,timing=timing,prompts=prompts,words=words,
                effects=effects,decision=verdict,passed=verdict["passed"],seed=656,draws=20000,
                peak_bytes=torch.cuda.max_memory_allocated()))
    print(verdict,{k:scores[k]["joint"] for k in ("Text",*ARMS)},flush=True)


@torch.no_grad()
def run(mode,prior,incoming,moments,cert,identity,folded,qwen,e5,out,spec):
    read_path.configure()
    require(mode in ("check","test"),"mode")
    bank = mixed_bank.verify(out,spec)
    info = mixed_bank.sources(prior,incoming,moments,cert,identity,folded)
    require(info["reader"]==bank["reader"] and info["pins"]==bank["pins"],"bank sources")
    if mode=="test":
        verify(out,spec)
    reader = Reader(qwen)
    require(reader.info==bank["reader"] and not reader.net.training,"Qwen revision")
    if mode=="check":
        check(reader,cert,identity,out,spec,bank)
    else:
        test(reader,out,spec,bank)


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
