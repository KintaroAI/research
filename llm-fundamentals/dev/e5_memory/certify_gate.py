"""F647. Reproduce F644 probes and adjudicate narrow cosine gaps independently."""
from pathlib import Path
from shutil import copyfile
import sys

import numpy as np
import torch
from memory_reader import Reader

from .audit import load, require, save
from .campaign import Setup, verify
from .canonical_gate import (CLASSES, SIZE, PINS, bank, fixtures, probe,
                             sources as original)
from .certify import certify
from .drift_cases import CELLS, validate
from .drift_path import project, record
from .drift_run import projection_data
from .lexical_gate import lexicon, select
from .model import digest
from .read_fit import load_adapter
from .read_path import configure
from .read_scores import gate as eligible
from .test_certify import fixtures as exact_cases
from .vocab_gate import F638, replay

PREVIOUS = {"qualification.json":"ac101d8b12e75a83a578fda2c2e70ef57e7a4935fc9faf9a56c8055028cb432b",
            "audit.json":"127fe78dec65dda6b48c7d3d04e40db79abf757dc038aa3356ad5c18bf138bda",
            "probe.json":"95a97217253388bf7cc1ee27f204c4e83a0aed68c1d3a61cae1f8f6dc42505c6"}


def sources(prior,codes,books,incoming,moments,lexical,aliases,previous):
    require(all(digest(previous/f)==s for f,s in {**PINS,**PREVIOUS}.items()),"F644 qualification")
    return original(prior,codes,books,incoming,moments,lexical,aliases)


def check_probes(reader,v,pool,out,previous,gate):
    archive = load(out/"aliases.json")
    old = load(previous/"probe.json")
    other = np.setdiff1d(np.arange(SIZE),pool.cpu().numpy())
    sample = torch.tensor(np.random.default_rng(641).choice(other,256,replace=False),device="cuda")
    details,certs = {},{}
    close = []
    for name,ids in (("known",pool),("unseen",sample)):
        r = details[name] = probe(reader,v,ids,archive["sample"][name])
        require(old[name]==r and r["bytes"]==len(ids) and r["winners"]==v.canonical[ids].tolist()
                and (name!="known" or r["literal"]==len(ids)),"unchanged probes")
        query = reader.embed(ids)
        best,scores,near = v.search(query)
        require(best[:,0].tolist()==r["winners"] and best[:,1].tolist()==r["runners"] and
                scores.tolist()==r["scores"] and near.tolist()==r["near"],"ranking replay")
        certs[name] = certify(v,reader.embed.weight,query,best,scores,near)
        require([x["index"] for x in certs[name]["cases"]]==near.nonzero().flatten().tolist(),
                "near winner coverage")
        for item in certs[name]["cases"]:
            i = item["index"]
            close.append((int(ids[i]),item["winner"],item["runner"]))
        gate.passed("self",name,len(ids))
        require(r["direct_sha256"]==r["reconstructed_sha256"] and r["changed"]==len(ids),
                "direct and rotated scores")
        gate.passed("direct",name,len(ids))
    require(close==[(v["id"],v["winner"],v["runner"]) for v in load(previous/"audit.json")["near"]],
            "F644 flagged choices")
    save(out/"probe.json",details)
    save(out/"certs.json",certs)
    require(digest(out/"probe.json")==PREVIOUS["probe.json"],"probe file")
    gate.passed("previous","flagged",len(close))
    gate.passed("previous","replayed",len(pool)+len(sample))
    gate.passed("self","shift",sum(v["changed"] for v in details.values()))


@torch.no_grad()
def check(prior,codes,books,incoming,moments,lexical,aliases,previous,qwen,out,spec):
    configure()
    out.mkdir(exist_ok=True,parents=True)
    require(not list(out.iterdir()),"fresh qualification")
    gate = Setup(out,spec)
    info = sources(prior,codes,books,incoming,moments,lexical,aliases,previous)
    fixtures(gate)
    for name,n in exact_cases().items():
        gate.passed("exact",name,n)
    reader = Reader(qwen)
    require(info==reader.info,"reader identity")
    v = bank(reader,qwen,aliases)
    require(v.info==load(previous/"qualification.json")["class_info"],"class table")
    for f in PINS:
        copyfile(aliases/f,out/f)
    archive = load(out/"aliases.json")
    table,train,union = projection_data(prior,incoming)
    tables = lexicon(union,reader)
    pool = tables[-1][1]
    require(len(pool)==81,"training choices")
    gate.passed("bank","open",len(v.canonical))
    gate.passed("bank","classes",len(v.ids))
    gate.passed("bank","pool",len(pool))
    check_probes(reader,v,pool,out,previous,gate)
    texts = load(incoming/"test.json")["cells"]
    soft = load(moments/"test.json")["cells"]
    discrete = load(lexical/"test.json")["cells"]
    model = load_adapter(moments/"Full","cuda")
    for cell in CELLS:
        data = texts[cell]
        validate(data["rows"],"test",cell)
        require(eligible(data["rows"],"owner",data["scores"]),("text",cell))
        gate.passed("text",cell,len(data["rows"])//8)
        x = record(prior,incoming,cell,"test")
        require(x.shape==(384,768) and np.isfinite(x).all(),"event bank")
        gate.passed("source",cell,len(x))
        if cell in soft:
            continuous,slots = project(reader,model,table,train,x)
            words = select(slots,tables,pool=True)
            replay(reader,cell,"RawSoft",continuous,soft[cell]["rows"],"RawFull")
            replay(reader,cell,"RawPool",reader.embed(words),discrete[cell]["rows"],"RawPoolFull")
            gate.passed("replay",cell,2*len(data["rows"]))
    gate.passed("source","cells",len(CELLS))
    gate.finish(files=(*PINS,"probe.json","certs.json"),reader=info,lexical=F638,
                vocabulary=archive["vocabulary"],class_info=v.info,previous=PREVIOUS)


if __name__=="__main__":
    args = tuple(map(Path,sys.argv[2:]))
    if sys.argv[1]=="check":
        check(*args)
    else:
        require(sys.argv[1]=="verify","mode")
        verify(*args[-2:])
        sources(*args[:8])
