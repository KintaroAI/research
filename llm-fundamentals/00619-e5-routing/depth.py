"""F619. Paired depth contrasts on frozen SQuAD results, bootstrap by article."""
from pathlib import Path
import sys

import numpy as np
from e5_memory.audit import load, require, save
from e5_memory.model import digest
from e5_memory.route_learn import dataset
from e5_memory.route_transfer import delta


def run(work,out):
    replay = load(out/"transfer_check.json")
    require(replay["transfer_sha256"]==digest(out/"transfer.npz"), "held-out replay mismatch")
    _,_,pos = dataset(work,"test")
    with np.load(work/"test.npz") as z:
        clusters = z["article"][pos]
    detail = {}
    with np.load(out/"transfer.npz") as data:
        for arm,control in (("B","A"),("C","A"),("D","D0")):
            paired = {}
            for name in ("direct16","direct","route","direct16_best","route_best"):
                a,b = (data[k+"_"+name] for k in (arm,control))
                paired[name] = [delta(x,y,clusters) for x,y in zip(a.T,b.T)]
            results = [(data[k+"_ranking"]==pos[:,None]).any(1) for k in (arm,control)]
            closed = results[1] & ~results[0]
            prior = results[0] & ~results[1]
            for label,k,subset in (("lost",arm,closed),("gained",control,prior)):
                coverage = data[k+"_route"][subset].sum(0)
                counts = -np.diff([subset.sum(),*coverage,0])
                require((counts>=0).all() and counts.sum()==subset.sum(),"partition")
                paired[label] = counts.tolist()
            detail[arm] = paired
            print(arm, "lost", paired["lost"],"gained",paired["gained"], "16-window deltas",
                  [(a["net"],np.round(a["ci95_pp"],2).tolist()) for a in paired["direct16"]],flush=True)
    save(out/"depth.json", detail)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
