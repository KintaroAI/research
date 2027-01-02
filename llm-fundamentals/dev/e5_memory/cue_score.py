"""F662. Link frozen local rankings to the addressed F656 answers."""
from pathlib import Path
import sys

import numpy as np
from .audit import load, require, save
from .campaign import verify
from .cue_index import SELECTORS, READERS, SEED, gold
from .cue_search import source
from .model import digest

DRAWS = 20000
REQUIRED = ("E5","Prior","NoRole","NoColor","Reverse")


def evaluate(raw,rows,events,predictions):
    scores,panels = {},{}
    truth = [gold(events,part,raw["questions"]) for part in raw["pools"]]
    for key in SELECTORS:
        found = np.zeros(8192,bool)
        hit = {a:np.zeros(8192,bool) for a in READERS}
        total = dict(at4=0,empty=0,ambiguous=0,visited=0)
        for pool,targets,lists in zip(raw["pools"],truth,predictions[key],strict=True):
            for (idx,record,role,answer),posting in zip(targets,lists,strict=True):
                require(len(set(posting))==len(posting) and
                        all(type(i)==int and 0<=i<64 for i in posting),"posting IDs")
                total["empty"] += int(not posting)
                total["ambiguous"] += int(key!="E5" and len(posting)>1)
                total["visited"] += 64 if key=="E5" else len(posting)
                total["at4"] += int(idx in posting[:4])
                if posting:
                    j = 2*record+role
                    found[j] = posting[0]==idx
                    result = rows[2*pool[posting[0]]+role]["pred"]
                    for a in READERS:
                        hit[a][j] = result[a]==answer
        readers = {}
        for a in READERS:
            grounded = hit[a]&found
            within = grounded.reshape(1024,8).all(1)
            joint = within.reshape(2,512).all(0)
            readers[a] = dict(correct=int(hit[a].sum()),grounded=int(grounded.sum()),
                              panels=int(within.sum()),joint=int(joint.sum()))
            if a=="Aligned":
                panels[key] = joint
        scores[key] = dict(address=int(found.sum()),**total,readers=readers)
    require(scores["Text"]["address"]==8192 and scores["Text"]["readers"]["Aligned"]["joint"]==442,
            "F656 addressing")
    return scores,panels


def paired(panels):
    rng = np.random.default_rng(SEED)
    def draw():
        ids = rng.integers(0,16,(DRAWS,16))
        return np.eye(16,dtype=int)[ids].sum(axis=1)
    left,right = draw(),draw()
    weights = (left[:,:,None]*right[:,None,:]).reshape(DRAWS,256)
    result = {}
    for key,mask in panels.items():
        if key=="Aligned":
            continue
        delta = panels["Aligned"].astype(int)-mask
        samples = weights@delta.reshape(2,256).sum(0)
        result[key] = dict(gained=int((delta>0).sum()),lost=int((delta<0).sum()),
                           net=int(delta.sum()),ci95_pp=np.quantile(samples*100/512,[.025,.975]).tolist())
    return result


def run(qwen,e5,mixed,out,spec):
    valid = verify(out,spec)
    source(mixed)
    files = dict(valid["files"],**{"qualification.json":digest(out/"qualification.json")})
    frozen = load(out/"ranks.json")
    require(frozen["files"]==files and not (out/"summary.json").exists(),"fresh, frozen ranks")
    files["ranks.json"] = digest(out/"ranks.json")
    scores,masks = evaluate(load(out/"archive.json"),load(mixed/"test.json")["rows"],
                            load(mixed/"events.json"),frozen["rankings"])
    effects = paired(masks)
    decision = dict(retained=int(masks["Aligned"].sum())>=398,
                    positive=all(effects[k]["ci95_pp"][0]>0 for k in REQUIRED))
    require(all(digest(out/k)==v for k,v in files.items()),"edited choices")
    save(out/"summary.json",dict(files=files,scores=scores,effects=effects,decision=decision,
                                 passed=all(decision.values()),seed=SEED,draws=DRAWS))
    print("F662 grounded joint",{k:int(v.sum()) for k,v in masks.items()},decision)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
