"""Descriptive cross-checks after the primary result. Do not use for budget selection."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from e5_memory.audit import load, log, require, save


def run(out):
    panel = load(out/"panel.json")
    report = load(out/"summary.json")
    by = {int(n):{} for n in report["scales"]}
    for row in log(out/"results.jsonl"):
        k = row["i"]
        q = panel[k]
        if q["group"] in ("old","newer"):
            by[row["n"]][k] = {a:q["support"][0] in row[a]["ranking"] for a in ("Flat","Time","Near")}

    def choices(table,keys):
        counts = Counter((table[k]["Time"],table[k]["Near"]) for k in keys if table[k]["Flat"])
        return dict(n=len(keys),flat=sum(counts.values()),both=counts[True,True],
                    only_time=counts[True,False],only_near=counts[False,True],neither=counts[False,False])

    result = dict(shared={},age={})
    first = {}
    for i,r in enumerate(panel):
        if r["group"]=="old":
            first.setdefault(r["support"][0],i)
    for n,records in by.items():
        old = [k for k in records if panel[k]["group"]=="old"]
        d = choices(records,old)
        ref = report["scales"][str(n)]["old"]
        require(d["flat"]==ref["Flat"]["all"] and
                d["only_time"]+d["both"]==ref["Time"]["kept"] and
                d["only_near"]+d["both"]==ref["Near"]["kept"],"shared")
        result["shared"][n] = d
    last = by[max(by)]
    newer = [k for k in last if panel[k]["group"]=="newer"]
    result["age"]["old_first"] = choices(last,list(first.values()))
    result["age"]["newer"] = choices(last,newer)
    for n in list(by)[1:]:
        keys = [k for k in newer if n//2<=panel[k]["support"][0]<n]
        require(len(keys)==24,"newer window coverage")
        result["age"][n] = choices(last,keys)

    # Insertions are deterministic. Changing the tree can alter when a
    # target is pruned even if all earlier summary vectors remain identical.
    consecutive = []
    for lo,hi in zip(by,list(by)[1:]):
        r = dict(low=lo,high=hi)
        for a in ("Flat","Time","Near"):
            b = {i for i in old if by[lo][i][a]}
            s = {i for i in old if by[hi][i][a]}
            r[a] = dict(lost=len(b-s),gained=len(s-b))
        consecutive.append(r)
    result["consecutive"] = consecutive
    result["placement"] = {}
    for arm in ("Near","Time"):
        # Number of nodes containing any descendants of the first 1,024.
        mask = np.arange(max(by))<1024
        first_block = []
        for h in range(1,13):
            meta = np.load(out/arm/f"meta_{h}.npy")
            mask = mask[meta[:,:2]].any(1)
            first_block.append(int(mask.sum()))
        result["placement"][arm] = first_block
    save(out/"overlap.json",result)
    print("Complementarity",result["shared"][max(by)])


if __name__=="__main__":
    run(Path(sys.argv[1]))
