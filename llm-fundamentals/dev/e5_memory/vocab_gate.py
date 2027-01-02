"""F641. Certify ordinary token coverage and both prior Full readouts."""
from pathlib import Path
import sys

import numpy as np
import torch
from memory_reader import Reader

from .audit import require, load
from .campaign import Setup, verify
from .drift_cases import CELLS, queries, validate
from .drift_path import project, read, record
from .drift_run import projection_data
from .lexical_gate import sources as earlier, lexicon, select
from .model import digest
from .read_fit import load_adapter
from .read_path import configure
from .read_scores import gate as eligible
from .vocab import Vocabulary


F638 = "0f31021de0de0e7565f854d49100c2df2f15902e5e50f3a0fa875e74c93b633f"
SIZE = 151643


def sources(prior,codes,books,incoming,moments,lexical):
    info = earlier(prior,codes,books,incoming,moments)
    require(digest(lexical/"audit.json")==F638,"F638 archive")
    for f,h in load(lexical/"audit.json")["files"].items():
        require(digest(lexical/f)==h,(f,"changed F638 file"))
    return info


def kinds(cell):
    return ("Raw","Byte") if cell in ("old","new") else ("Raw",)


def bank(reader,qwen):
    v = Vocabulary(reader)
    doc = load(qwen/"tokenizer.json")
    universe = sorted(doc["model"]["vocab"].values())
    require(v.ids.tolist()==universe==list(range(SIZE)) and
            not set(universe).intersection(t["id"] for t in doc["added_tokens"]),"ordinary IDs")
    require(v.table.shape==(SIZE,2048) and v.table.dtype==torch.float32 and
            not torch.backends.cuda.matmul.allow_tf32,"full precision")
    return v


def fixtures():
    ids = torch.tensor([19,17])
    table = torch.eye(2)
    candidate = Vocabulary.from_bank(ids,table)
    got,_,near = candidate.search(torch.ones(1,2))
    require(got.tolist()==[[17,19]] and near.item()==1,"tie")
    for query in (torch.zeros(1,2),torch.tensor([[float('nan'),1.]])):
        try:
            candidate.search(query)
        except (ValueError,RuntimeError,AssertionError):
            continue
        raise ValueError("invalid slot accepted")


def replay(reader,cell,kind,slots,source,arm):
    rows = list(queries("test",cell))
    read(reader,rows,kind,slots)
    require(all(r[k][kind]==b[k][arm] for k in ("pred","top")
                for r,b in zip(rows,source,strict=True)),(cell,kind,"reference changed"))


@torch.no_grad()
def check(prior,codes,books,incoming,moments,lexical,qwen,out,spec):
    configure()
    out.mkdir(exist_ok=True,parents=True)
    require(not list(out.iterdir()),"fresh qualification")
    gate = Setup(out,spec)
    info = sources(prior,codes,books,incoming,moments,lexical)
    fixtures()
    gate.passed("mechanics","tie",1)
    gate.passed("mechanics","invalid",2)
    reader = Reader(qwen)
    require(info==reader.info,"reader identity")
    vocab = bank(reader,qwen)
    table,train,union = projection_data(prior,incoming)
    tables = lexicon(union,reader)
    pool = tables[-1][1]
    require(len(pool)==81,"training choices")
    other = np.setdiff1d(np.arange(SIZE),pool.cpu().numpy())
    sample = torch.tensor(np.random.default_rng(641).choice(other,256,replace=False),device="cuda")
    for name,ids in (("known",pool),("unseen",sample)):
        closest,_,ties = vocab.search(reader.embed(ids).float())
        require(torch.equal(closest[:,0],ids) and not ties.any().item(),"self match")
        if name=="known":
            require((closest[:,0]!=pool.roll(1)).all().item(),"rotated self")
        gate.passed("self",name,len(ids))
    gate.passed("self","shift",len(pool))
    gate.passed("bank","open",len(vocab.ids))
    gate.passed("bank","pool",len(pool))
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
    gate.finish(reader=info,lexical=F638,vocabulary=vocab.info)


if __name__=="__main__":
    args = tuple(map(Path,sys.argv[2:]))
    if sys.argv[1]=="check":
        check(*args)
    else:
        require(sys.argv[1]=="verify","mode")
        verify(*args[-2:])
        sources(*args[:6])
