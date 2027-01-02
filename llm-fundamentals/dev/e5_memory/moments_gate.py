"""F637. Prepare the only old feature statistic, pin the previous readers and validate logits."""
from pathlib import Path
import sys

import numpy as np
import torch
from memory_reader import Reader

from .audit import load, require
from .campaign import Setup, verify
from .drift_cases import queries, validate
from .drift_gate import confirm
from .drift_path import project, read, record
from .drift_run import projection_data
from .model import digest
from .moments import prepare
from .read_fit import FILES, load_adapter
from .read_scores import gate as eligible


F636 = dict(audit="7da0844f4fd31b60fb2d20d87e6c174207842ebbefb25f12036fa603502b1f38",
            test="c6f08de654962ca7953b125e101041056750f7cf948e4ce3ee50d464d24477bc")


def sources(prior,codes,books,incoming):
    info = confirm(prior,codes,books)
    for name,h in F636.items():
        require(digest(incoming/(name+".json"))==h,"F636 outcomes")
    audit = load(incoming/"audit.json")
    proof = load(incoming/"qualification.json")
    require(audit["decision"]==dict(acquired=True,retained=False,byte_pass=False,overall=False)
            and proof["reader"]==info and proof["prior_sha256"]==digest(prior/"adapter.pt"),
            "F636 prerequisites")
    for f,h in {**proof["files"],**audit["files"]}.items():
        require(digest(incoming/f)==h,("F636 input",f))
    require(proof["files"]["old_byte.npz"]==digest(codes/"Byte.npz"),"archived keys")
    return info


@torch.no_grad()
def check(prior,codes,books,incoming,qwen,out,spec):
    out.mkdir(parents=True,exist_ok=True)
    require(not list(out.iterdir()),"fresh folder")
    info = sources(prior,codes,books,incoming)
    gate = Setup(out,spec)
    moment = prepare(prior,out)
    gate.passed("summary","hidden",moment["features"])
    for name in ("check","damage","toy"):
        gate.passed("summary",name,1)
    gate.passed("pin","sources",3)
    gate.passed("pin","train",moment["rows"])
    audit = load(incoming/"audit.json")
    require(audit["splits"]["test"]["pairs"]==24,"held-out pairs")
    gate.passed("pin","pairs",24)
    text = load(incoming/"test.json")["cells"]
    pilot = load(incoming/"pilot.json")["new"]
    require(pilot["scores"]["Text"]["panels"]-pilot["scores"]["Raw0"]["panels"]==16,"headroom")
    gate.passed("eligibility","headroom",16)
    reader = Reader(qwen)
    require(reader.info==info,"reader setup")
    model = load_adapter(prior,"cuda")
    table,train,union = projection_data(prior,incoming)
    require(np.flatnonzero((union!=union[0]).any(0)).tolist()==[0,1,3,5,6],"projection targets")
    gate.passed("storage","positions",5)
    for cell in ("old","new"):
        rows = list(queries("test",cell))
        validate(rows,"test",cell)
        ref = text[cell]["rows"]
        validate(ref,"test",cell)
        require(eligible(ref,"owner",text[cell]["scores"]),(cell,"text eligibility"))
        for name,group in ((("Raw0","raw"),("Byte0","byte")) if cell=="old" else (("Raw0","incoming"),)):
            x = record(prior,incoming,cell,"test",name=="Byte0")
            soft,_ = project(reader,model,table,train,x)
            read(reader,rows,name,soft)
            # F636 records keep a single Soft address across every checkpoint.
            require(all(r["address"]["Soft"]==base["address"]["Soft"] and
                        all(r[k][name]==base[k][name] for k in ("pred","top"))
                        for r,base in zip(rows,ref,strict=True)),(cell,name,"F636 prediction"))
            gate.passed("reference",group,len(rows))
    gate.passed("eligibility","cells",2)
    gate.passed("storage","cells",2)
    gate.passed("storage","keys",768)
    gate.finish(["moment.npy"],moment=moment,reader=info,prior_sha256=digest(prior/"adapter.pt"),
                incoming={f:digest(incoming/f) for f in FILES},reference=F636)


if __name__=="__main__":
    args = tuple(map(Path,sys.argv[2:]))
    if sys.argv[1]=="check":
        from .read_path import configure
        configure()
        check(*args)
    else:
        require(sys.argv[1]=="verify","mode")
        sources(*args[:4])
        verify(*args[-2:])
