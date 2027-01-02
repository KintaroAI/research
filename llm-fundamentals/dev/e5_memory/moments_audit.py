"""F637 CPU check of answers, control permutations and retention decisions."""
from pathlib import Path
import sys
import numpy as np
from tokenizers import Tokenizer

from memory_fetch import FILES
from .audit import load, save, require
from .bridge_audit import verify_top
from .campaign import verify
from .drift_audit import measures
from .model import digest
from .moments_math import check as check_math
from .read_audit import archive


MODELS = ("Zero","Full","Diagonal")
FORMATS = ("Raw","Byte")
ARMS = tuple(k+m for k in FORMATS for m in MODELS)
REFERENCE = ("Text","Empty","ReverseText","Raw0","Byte0")


def recount(current,prior,tokenizer,arms=ARMS):
    rows = current["rows"]
    require(len(rows)==len(prior)==1024,"owner coverage")
    expected = set(REFERENCE)|{a+k for a in arms for k in ("","Fixed","Unrelated")}
    seen = {}
    for i,(r,b) in enumerate(zip(rows,prior,strict=True)):
        require(r.keys()==b.keys() and all(r[k]==v for k,v in b.items() if k not in ("pred","top")),
                (i,"unmodified query"))
        for field in ("pred","top"):
            require(r[field].keys()==expected and all(r[field][a]==b[field][a] for a in REFERENCE),
                    (i,"frozen decisions"))
        for arm in arms:
            for suffix in ("","Fixed","Unrelated"):
                name = arm+suffix
                key = arm,r["address"][suffix or "Soft"],r["suffix"]
                value = r["pred"][name],r["top"][name]
                winner = verify_top(value[1],value[0],(i,name))
                if value[0] is not None:
                    require(tokenizer.decode([winner],skip_special_tokens=False)==value[0],"winner")
                require(seen.setdefault(key,value)==value,(i,name,"counterfactual address"))
    require(len(seen)==768*len(arms) and set(current["scores"])==expected,"unique coverage")
    scores,complete = {},{}
    for arm in sorted(expected):
        scores[arm],complete[arm] = measures(rows,arm,current["scores"][arm])
    return scores, complete


def resamples(seed):
    labels,_ = archive(False)
    names = sorted(set(labels))
    require(len(labels)==128 and len(names)==24,"pair clusters")
    draws = np.random.default_rng(seed).multinomial(24,[1/24]*24,20000)
    return draws[:,[names.index(p) for p in labels]]


def contrast(got,base,observed,weights):
    change = np.array([int(i in got)-int(i in base) for i in range(128)])
    ratios = (weights@change)/weights.sum(1)
    require(observed["lost"]==len(base-got) and observed["gained"]==len(got-base)
            and observed.get("retained",len(got&base))==len(got&base),"changed panels")
    diff = observed["diff"]
    require(diff["articles"]==24 and diff["point"]==change.mean()
            and np.allclose(np.percentile(ratios,[2.5,97.5]),diff["ci95"],atol=1e-12,rtol=0),
            "bootstrap")


def compare(cell,solved,weights,arms=ARMS):
    require(set(cell["pairs"])==set(arms),"arms")
    for arm in arms:
        keys = {"Raw0","Text",arm+"Fixed",arm+"Unrelated"}
        if arm.startswith("Byte"):
            keys.add("Byte0")
        require(cell["pairs"][arm].keys()==keys,"references")
        for k,obs in cell["pairs"][arm].items():
            contrast(solved[arm],solved[k],obs,weights)


def decide(result,model,complete,scores):
    arm = "Raw"+model
    old,new = complete["old"],complete["new"]
    pairs = result["cells"]["new"]["pairs"][arm]
    acquired = (scores["new"][arm]["rows"]>=717 and 2*len(new[arm]&new["Text"])>=len(new["Text"])
                and len(new[arm])-len(new["Raw0"])>=16 and
                min(pairs[k]["diff"]["ci95"][0] for k in ("Raw0",arm+"Fixed",arm+"Unrelated"))>0)
    before,now = old["Byte0"],old["Byte"+model]
    require(len(before)==116 and len(old["Raw0"])==118,"reference")
    check = dict(acquired=acquired,retained=len(old["Raw0"]&old[arm])>=107,
                 byte_pass=len(before&now)>=105 and len(now&old["Raw0"])>=107)
    require(result["decision"][model]==check,"decision")
    return check


def run(prior,codes,books,incoming,qwen,out,spec):
    verify(out,spec)
    require(digest(incoming/"test.json")=="c6f08de654962ca7953b125e101041056750f7cf948e4ce3ee50d464d24477bc"
            and digest(qwen/"tokenizer.json")==FILES["tokenizer.json"],"originals")
    source = load(incoming/"test.json")["cells"]
    result = load(out/"test.json")
    numeric = check_math(prior,incoming,out)
    tokenizer = Tokenizer.from_file(str(qwen/"tokenizer.json"))
    complete,scores = {},{}
    weights = resamples(637)
    for key in ("old","new"):
        cell = result["cells"][key]
        scores[key],solved = recount(cell,source[key]["rows"],tokenizer)
        complete[key] = solved
        compare(cell,solved,weights)
        for kind in FORMATS:
            for m in ("Zero","Diagonal"):
                contrast(solved[kind+"Full"],solved[kind+m],cell["comparison"][kind+m],weights)
    decisions = {m:decide(result,m,complete,scores) for m in MODELS}
    files = {f:digest(out/f) for f in ["test.json","qualification.json","moment.npy"]+
             [m+"/"+f for m in MODELS for f in ("fit.json","adapter.pt")]}
    save(out/"audit.json",dict(files=files,decisions=decisions,scores=scores,numeric=numeric))
    print("Verified output matrices, old and new decisions and paired intervals.",decisions)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
