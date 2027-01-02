"""F664. Check the reported answer and complete-panel counts from raw top two."""
from pathlib import Path
import sys

import numpy as np
from .audit import load, require,save


def check(held,out):
    gold = np.load(held/"gold.npy",allow_pickle=False)
    require(gold.shape==(2112,2),"held roles")
    report = load(out/"audit.json")
    verified = {}
    for folder,arm in ((held,"Varied1024"),(out,"Partner1024")):
        with np.load(folder/"test.npz",allow_pickle=False) as z:
            ids,values = z[arm+"Ids"],z[arm+"Values"]
        require(ids.shape==values.shape==(2112,2,2) and np.isfinite(values).all(),"top two")
        ok = ((ids[...,0]==gold)&(values[...,0]>values[...,1])).reshape(66,8,8)
        counters = {}
        for pairs,subset in (("original",ok[:8]),("unused",ok[8:45]),("outside",ok[45:])):
            for colors,m in (("training",subset[:,:4]),("unused",subset[:,4:])):
                r = report["groups"][pairs][colors]
                t = r["scores"][arm]
                correct = int(m.sum())
                panels = int(np.sum(m.sum(2)==8))
                require((r["requests"],r["n"],t["rows"],t["panels"])==
                        (m.size,m.size//8,correct,panels),(arm,pairs,colors))
                counters[pairs+"_"+colors] = [correct,panels]
        verified[arm] = counters
        print(arm,counters["outside_unused"])
    require(verified["Varied1024"]["outside_unused"]==[150,0],"F660 reference")
    save(out/"verified.json",verified)


if __name__=="__main__":
    check(*map(Path,sys.argv[1:]))
