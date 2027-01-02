"""F651. Require the archived projection, intervention and old moment before fitting."""
from pathlib import Path
import sys

import numpy as np
import torch
from memory_reader import Reader

from .actors_run import PIN,ask,compare,pin,prompts
from .audit import require,load
from .campaign import Setup
from .drift_cases import CELLS
from .drift_path import record
from .drift_run import projection_data
from .identity_fit import qualification
from .lexical_gate import fixture,lexicon,select
from .model import digest
from .prefix_model import snapshot
from .read_fit import FILES,load_adapter
from .read_path import configure
from .vocab_gate import sources,kinds

ORACLE = "6f06d13f82e08d3c4859a83f483527132fefb8d0e442a0088c26e41b18e5333d"


@torch.no_grad()
def check(prior,incoming,cert,qwen,out,spec,moments,lexical,codes,books,oracle):
    configure()
    gate = Setup(out,spec)
    info = sources(prior,codes,books,incoming,moments,lexical)
    require(pin(cert)==info and digest(oracle/"audit.json")==ORACLE,"previous decisions")
    diagnosis = load(oracle/"audit.json")
    require(diagnosis["passed"] and all(digest(oracle/f)==h for f,h in diagnosis["files"].items()),
            "actor repair did not qualify")
    gate.passed("prior","oracle",1)
    old = load(out/"old.json")
    meta = qualification(prior,incoming,moments,out)
    require(old["identity_error"]<=1e-11 and old["damaged_error"]>1e-6 and
            old["principal_error"]<=1e-12 and old["bytes"]==4206600 and meta["zero_error"]<=1e-11
            and meta["bias"]==1,"moment checks")
    for k,n in (("features",old["features"]),("old",old["rows"]),("incoming",meta["deranged"])):
        gate.passed("features",k,n)
    gate.passed("damage","moment",1)
    gate.passed("geometry","moment",1)
    gate.passed("geometry","initial",old["rows"])
    gate.passed("damage","training",meta["deranged"])
    gate.passed("baseline","parameters",meta["reproduced"])
    reader = Reader(qwen)
    state = snapshot(reader)
    require(reader.info==info and not reader.net.training,"reader")
    _,_,union = projection_data(prior,incoming)
    tables = lexicon(union,reader)
    words,ids = tables[-1]
    require(words.shape==(81,2048),"vocabulary")
    np.savez(out/"pool.npz",ids=ids.cpu().numpy(),table=words.cpu().numpy())
    gate.passed("geometry","lexicon",len(words))
    gate.passed("geometry","tie",fixture())
    gate.passed("prior","tokens",len(ids))
    gate.passed("prior","paired",load(incoming/"audit.json")["splits"]["test"]["pairs"])
    reference = load(cert/"test.json")["cells"]
    net = load_adapter(moments/"Full","cuda")
    signals = {}
    records = requests = 0
    with np.load(cert/"words.npz",allow_pickle=False) as banks:
        for cell in CELLS:
            for kind in kinds(cell):
                name = cell+"_"+kind
                rows = prompts(cell)
                x = record(prior,incoming,cell,"test",kind=="Byte")
                signals[name] = digest(incoming/(cell+"_byte.npz") if kind=="Byte" else
                    prior/"test.npy" if cell=="old" else incoming/(cell+"_test.npy"))
                slots = net(torch.as_tensor(x,device="cuda"))
                ids = select(slots,tables,pool=True).cpu().numpy()
                require(np.array_equal(slots.cpu().numpy(),banks[name+"Slots"]) and
                        np.array_equal(ids,banks[name+"Pool"]),"F647 input replay")
                require(all(r["address"]["Reverse"]==(r["address"]["Soft"]^2) for r in rows) and
                        (x!=x[np.arange(len(x))^2]).any(1).all(),"damaged order ineffective")
                ask(reader,rows,"Base",ids)
                for suffix in ("","Fixed","Unrelated"):
                    compare(rows,"Base"+suffix,reference[cell],kind+"Pool"+suffix)
                records += len(x)
                requests += len(rows)
    require(snapshot(reader)==state,"Qwen changed")
    gate.passed("baseline","records",records)
    gate.passed("baseline","prompts",requests)
    gate.passed("damage","reversed",records)
    gate.passed("damage","addresses",2*requests)
    gate.finish(["moment.npy","old.json"],prior_sha256=digest(prior/"adapter.pt"),reader=info,
                cert_sha256=PIN,oracle_sha256=ORACLE,incoming={f:digest(incoming/f) for f in FILES},
                fit=meta,signals=signals,pool_sha256=digest(out/"pool.npz"))


if __name__=="__main__":
    check(*map(Path,sys.argv[1:]))
