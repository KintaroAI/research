"""F663. Reproduce all previous floors and qualify the new packed representation."""
from pathlib import Path
from shutil import copyfile
import sys

from .audit import require,load
from .campaign import Setup,verify as admitted
from .graph_gate import inputs,reference
from .model import digest
from .quant_gate import early
from .quant_keys import exhaustive
from .quant_order_gate import sources,intact,KERNEL
from .six_keys import prepare,fixtures
from .six_pack import fixtures as restore

PIN = "866e9e5f210c18b0ad49fa7be28fdf4432acbe8a1c9a3f15e193dcc9e260f1fd"


def prior_results(cap,place,deferred,quant,orders):
    src = sources(cap,place,deferred,quant)
    require(digest(orders/"audit.json")==PIN,"F661 pin")
    original = load(orders/"audit.json")
    intact(orders,original["files"])
    require(not original["passed"] and not original["decision"]["quality"] and
            original["common"]["old"]["RR"]["kept"]==493,"no order problem to solve")
    return src,original


def run(prior,cap,place,deferred,quant,orders,out,spec):
    out.mkdir(exist_ok=True,parents=True)
    require(not list(out.iterdir()),"fresh admission required")
    gate = Setup(out,spec)
    source,old = prior_results(cap,place,deferred,quant,orders)
    for f in KERNEL:
        copyfile(quant/f,out/f)
    intact(out,source["quant"],KERNEL)
    for name,part in old["placements"].items():
        require(len(part["ids"]["Flat"]["retained"])==580 and
                part["cost"]["RR"]["queries"]==part["cost"]["QQ"]["queries"]==934 and
                part["old"]["QQ"]["kept"]==len(part["ids"]["QQ"]["retained"]),"previous rankings")
        gate.passed("orders",name,934)
    for key,count in {**fixtures(),**restore(out)}.items():
        gate.passed("codec",key,count)
    x,cues,panel = inputs(prior)
    refs = reference(prior)
    keys = prepare(out,x)
    gate.passed("source","records",len(keys))
    gate.passed("source","bytes",load(out/"codec.json")["bytes"])
    initial = early(out,x,keys,cues,panel,refs)
    require(initial["Raw"]==load(orders/"qualification.json")["initial"]["Raw"],"prefix raw")
    for a,v in initial.items():
        require(min(v["flat"],v["graph"])>=.8*192 and
                max(v["flat_displaced"],v["graph_displaced"])<=.05*192,(a,"prefix signal"))
        gate.passed("prefix",a,192)
    exhaustive(x,keys,cues,refs,out)
    require(load(out/"exact.json")["Flat"]["ranking"]==
            load(quant/"exact.json")["Flat"]["ranking"],"reference")
    gate.passed("source","queries",len(cues))
    gate.finish((*KERNEL,"keys.npy","six.npz","codec.json","exact.json"),
                pin=PIN,source=source,initial=initial,shared=dict(RR=old["ids"]["RR"]["retained"]))


def verify(prior,cap,place,deferred,quant,orders,out,spec):
    proof = admitted(out,spec)
    source,old = prior_results(cap,place,deferred,quant,orders)
    require(proof["source"]==source and proof["pin"]==PIN and
            proof["shared"]["RR"]==old["ids"]["RR"]["retained"],"qualification changed")
    inputs(prior)
    reference(prior)
    return proof


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
