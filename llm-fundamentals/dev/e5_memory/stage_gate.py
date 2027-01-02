"""F657. Require both original paths before crossing the intermediate selections."""
from pathlib import Path
import sys

from .audit import load, require
from .campaign import Setup, verify


def run(mode,out,spec):
    if mode=="verify":
        return verify(out,spec)
    require(mode=="check","mode")
    gate = Setup(out,spec)
    a,b = load(out/"articles_gate.json"),load(out/"open_gate.json")
    require(a["articles"]==44 and a["flat"]==8154 and a["counts"]==[3243,3278,1918]
            and a["endpoints"]==dict(J=7948,S=7913),"article counts")
    gate.passed("split","articles",44)
    gate.passed("split","questions",sum(a["counts"]))
    gate.passed("split","flat",a["flat"])
    for k,v in a["endpoints"].items():
        gate.passed("earlier",k,v)
    gate.passed("split","rotated",1693)
    for k,v in dict(histories=500,eligible=470,missing=30,over_budget=14,single=170,multi=300,
                    singletons=64,checks=1000).items():
        require(b[k]==v,(k,"LME count"))
        gate.passed("histories",k,v)
    for arm,targets in (("J",(383,454,118959,7936)),("S",(372,450,118610,7867))):
        r = b["arms"][arm]
        require(tuple(r[k] for k in ("all","any","reads","candidates"))==targets,(arm,"replay"))
        gate.passed("transfer",arm,r["matched"])
    gate.passed("stage","reachability",3)
    gate.finish(["articles_gate.json","open_gate.json",*a["files"]])


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
