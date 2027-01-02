"""F632. Equal search work, exact membership and off-article calibration."""
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np

from .audit import require
from .campaign import Setup, verify
from .dual import METHODS, path, routes
from .dual_placement import orders, certify
from .graph_gate import GROUPS, disjoint, examples, reference
from .growth import ARMS, CHUNK, D, Forest, SIZES, work
from .growth_gate import inputs


class Ties:
    """All equal originals with chronological child pointers, no allocated vector table."""
    def __init__(self,n,h,roots,v):
        self.waiting = list(range(n-roots,n))
        self.h = h
        self.v = v
        ids = np.arange(n)
        m = np.stack((2*ids,2*ids+1),axis=1)
        self.meta = [m[j:j+CHUNK] for j in range(0,n,CHUNK)]

    def gather(self,ids):
        return np.broadcast_to(self.v,(len(ids),D))

    def first(self,i):
        return i<<self.h


def fixtures():
    v = np.zeros(D,dtype=np.float32)
    v[1] = 1
    for j,n in enumerate(SIZES):
        structure = work(n,False)
        layers = [Ties(size,h,r,v)
                  for h,(size,r) in enumerate(zip(structure["levels"],structure["roots"]))]
        tree = SimpleNamespace(n=n,levels=layers)
        row = routes({a:tree for a in ARMS},v,j)
        for a,z in row.items():
            require(z["ranking"]==[0,1,2,3] and z["scores"]==[1.]*4,"tied results")
        require(row["Dual"]["reads"]==704+188*j and len(row["Dual"]["leaves"])==62
                and len(row["WideTime"]["leaves"])==124, "duplicate charges")
    for a in ARMS:
        tree = Forest(a)
        for i in range(68):
            tree.insert(v)
            if i in (0,1,4,30,31,32,33,62,63,67):
                r = path(tree,v)
                require(r["ranking"]==list(range(min(i+1,4))) and max(r["leaves"])<=i,
                        "prefix or tie")


def qualify(prior,out,spec):
    out.mkdir(exist_ok=True,parents=True)
    gate = Setup(out,spec)
    x,q,panel = inputs(prior)
    ref = reference(prior)
    first = examples(panel)
    rotate = disjoint(panel,first)
    for k,v in zip(("records","cues","requests"),map(len,(x,q,ref))):
        gate.passed("pinned",k,v)
    for a,v in GROUPS.items():
        gate.passed("scoring",a,v)
    fixtures()
    for k,v in (("sizes",8),("duplicates",1),("ties",2)):
        gate.passed("mechanics",k,v)
    trees = {a:Forest(a) for a in ARMS}
    for v in x[:1024]:
        for t in trees.values():
            t.insert(v)
    measure = {a:[0,0] for a in METHODS}
    for target,i in first.items():
        row = routes(trees,q[i],i)
        for a,t in trees.items():
            require(path(t,q[i],full=True)["ranking"]==ref[1024,i]["Flat"]["ranking"],
                    "full access")
            require(row[a]["selected"]==ref[1024,i][a]["selected"],"F624 initial replay")
        for a,z in row.items():
            require(max(z["leaves"])<1024 and len(set(z["ranking"]))==4,"visibility")
            measure[a][0] += target in z["ranking"]
            measure[a][1] += rotate[target] in z["ranking"]
    print(measure,flush=True)
    gate.passed("repeat","initial",len(first))
    for a,(good,bad) in measure.items():
        if good>=.8*192 and bad<=.05*192:
            gate.passed("rotation",a,len(first))
        else:
            gate.rows.append(dict(metric="rotation",group=a,value=0,count=len(first)))
    placement = certify(x,q,ref,orders())
    for k in ("orders","queries"):
        gate.passed("placements",k,placement[k])
    gate.finish(cues=measure,placement=placement)


if __name__=="__main__":
    prior,out,spec = map(Path,sys.argv[2:])
    if sys.argv[1]=="check":
        qualify(prior,out,spec)
    else:
        require(sys.argv[1]=="verify","unknown action")
        verify(out,spec)
        inputs(prior)
        reference(prior)
