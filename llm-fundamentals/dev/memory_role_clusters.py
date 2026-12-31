"""F602 post hoc sensitivity to recurring people and repeated observations."""
from collections import defaultdict
from pathlib import Path
import sys
import json
import numpy as np


def describe(rows):
    pairs = defaultdict(list)
    events = {}
    for i in range(0,len(rows),4):
        block = rows[i:i+4]
        arm = lambda k: int(all(r["arms"][k]==r["arms"]["exact"] for r in block))
        key = tuple(sorted([block[0]["x"],block[0]["y"]]))
        pairs[key].append(arm("record")-arm("direct"))
        for r in block:
            values = [a==b for a,b in zip(r["arms"]["record"],r["arms"]["exact"],strict=True)]
            assert events.setdefault(r["event"],values)==values
    n = np.array([len(p) for p in pairs.values()])
    d = np.array([sum(p) for p in pairs.values()])
    samples = np.random.default_rng(6020).integers(len(n),size=(5000,len(n)))
    draws = d[samples].sum(1)/n[samples].sum(1)
    return dict(pairs=len(n),distinct=len(events),distinct_hits=sum(map(sum,events.values())),
                pair_gain=[d.sum()/n.sum(),*np.quantile(draws,[.025,.975]).tolist()],
                omit_one=[min((d.sum()-d)/(n.sum()-n)),max((d.sum()-d)/(n.sum()-n))])


if __name__=="__main__":
    for tag in ("known","new"):
        rows = json.loads((Path(sys.argv[1])/(tag+".json")).read_text())
        print(tag,json.dumps(describe(rows)))
