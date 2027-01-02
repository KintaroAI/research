"""F644. Qualify exact input-vector classes. Literal IDs remain a separate measurement."""
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
import sys

import numpy as np
import torch
from memory_reader import Reader, START

from .audit import load, require, save
from .campaign import Setup, verify
from .canonical import ATOL, Vocabulary
from .drift_cases import CELLS, validate
from .drift_path import project, record
from .drift_run import projection_data
from .lexical_gate import lexicon, select
from .model import digest
from .read_fit import load_adapter
from .read_path import configure
from .read_scores import gate as eligible
from .vocab_gate import F638, SIZE, replay, sources as previous

CLASSES = 149773
PINS = {"aliases.json":"1c9bdf99d539f58c50c962d43632a7bd16e8ac7d0b310c866566b319a742ac5a",
        "canonical.npy":"e8cf42798a5638906dc642a07ad01fbee5830e503e1b822f78ba44aec0068b69"}


def sources(prior,codes,books,incoming,moments,lexical,aliases):
    require(digest(aliases/"qualification.json")==
            "39a18fd1a3acd7db8b1e037d9f3a2fa8ade529ba74200fed24556950eae0b7d1" and
            load(aliases/"qualification.json")["files"]==PINS and
            all(digest(aliases/f)==h for f,h in PINS.items()),"F641 probes")
    return previous(prior,codes,books,incoming,moments,lexical)


def bank(reader,qwen,aliases):
    prior = load(aliases/"aliases.json")
    doc = load(qwen/"tokenizer.json")
    require(sorted(doc["model"]["vocab"].values())==list(range(SIZE))
            and all(t["id"]>=SIZE for t in doc["added_tokens"]),"ordinary vocabulary")
    v = Vocabulary(reader)
    require(v.table.shape==(CLASSES,2048) and v.table.dtype==torch.float64 and
            v.info["ordinary"]==SIZE and v.info["multiple"]==56 and v.info["affected"]==1926 and
            not torch.backends.cuda.matmul.allow_tf32,"class coverage")
    require(np.array_equal(v.canonical.cpu().numpy(),np.load(aliases/"canonical.npy")),
            "F641 class partition")
    raw = reader.embed.weight[:SIZE]
    require(raw.dtype==torch.bfloat16 and
            sha256(raw.view(torch.uint8).cpu().numpy()).hexdigest()==prior["bytes_sha256"],
            "F641 input rows")
    return v


def fixtures(gate):
    ids = torch.tensor([19,17,7,6])
    values = torch.tensor([[0,1],[1,0],[1,0],[1,1.e-6]],dtype=torch.float64)
    v = Vocabulary.from_bank(ids,values)
    require(v.canonical.tolist()==[6,7,7,19],"byte classes")
    gate.passed("mechanics","alias",1)
    got,scores,near = v.search(values[1])
    require(got.tolist()==[7,6] and 0<(scores[0]-scores[1]).item()<ATOL and
            near.item()==1,"near but different")
    gate.passed("mechanics","near",1)
    got,_,near = Vocabulary.from_bank(ids[:2],values[:2]).search(torch.ones(1,2))
    require(got.tolist()==[[17,19]] and near.item()==1,"ties")
    gate.passed("mechanics","tie",1)
    for x in (torch.zeros(2),torch.tensor([float("nan"),1.])):
        try:
            v.search(x)
        except ValueError:
            continue
        raise ValueError("invalid vector")
    gate.passed("mechanics","invalid",2)


def probe(reader,v,ids,prior):
    require(ids.tolist()==prior["ids"],"changed probes")
    candidates,scores,near = v.search(reader.embed(ids))
    found = candidates[:,0]
    shifted = found.roll(1)
    equal = (reader.embed(ids).view(torch.uint8)==reader.embed(found).view(torch.uint8)).all(1)
    damaged = (reader.embed(ids).view(torch.uint8)!=reader.embed(shifted).view(torch.uint8)).any(1)
    direct,rebuilt = sha256(),sha256()
    changed = 0
    for start in range(0,len(ids),32):
        part = slice(start,start+32)
        prefix = reader.tokens([START]).expand(len(ids[part]),-1)
        def prompt(tokens):
            return torch.cat([prefix,tokens[part,None]],1)
        x = reader.net(input_ids=prompt(ids),logits_to_keep=1,use_cache=False).logits[:,-1].float()
        y = reader.logits(reader.embed(prompt(found)))
        z = reader.logits(reader.embed(prompt(shifted)))
        require(all(torch.isfinite(t).all() for t in (x,y,z)),"reader scores")
        direct.update(x.contiguous().cpu().numpy())
        rebuilt.update(y.contiguous().cpu().numpy())
        changed += int((damaged[part] & (x!=z).any(1)).sum())
    return dict(ids=ids.tolist(),winners=found.tolist(),runners=candidates[:,1].tolist(),
                scores=scores.tolist(),near=near.tolist(),direct_sha256=direct.hexdigest(),
                reconstructed_sha256=rebuilt.hexdigest(),changed=changed,
                literal=int((found==ids).sum()),bytes=int(equal.sum()))


@torch.no_grad()
def check(prior,codes,books,incoming,moments,lexical,aliases,qwen,out,spec):
    configure()
    out.mkdir(exist_ok=True,parents=True)
    require(not list(out.iterdir()),"fresh qualification")
    gate = Setup(out,spec)
    info = sources(prior,codes,books,incoming,moments,lexical,aliases)
    fixtures(gate)
    reader = Reader(qwen)
    require(info==reader.info,"reader identity")
    v = bank(reader,qwen,aliases)
    for f in PINS:
        copyfile(aliases/f,out/f)
    archive = load(out/"aliases.json")
    table,train,union = projection_data(prior,incoming)
    tables = lexicon(union,reader)
    pool = tables[-1][1]
    require(len(pool)==81,"training choices")
    other = np.setdiff1d(np.arange(SIZE),pool.cpu().numpy())
    sample = torch.tensor(np.random.default_rng(641).choice(other,256,replace=False),device="cuda")
    details = {}
    def mark(metric,name,n,ok):
        gate.rows.append(dict(metric=metric,group=name,count=n,value=int(ok)))
        print(metric,name,n,ok,flush=True)
    for name,ids in (("known",pool),("unseen",sample)):
        r = details[name] = probe(reader,v,ids,archive["sample"][name])
        print(name,r["literal"],r["bytes"],r["changed"],"max near",max(r["near"]),flush=True)
        mark("self",name,len(ids),r["bytes"]==len(ids) and not any(r["near"]) and
             r["winners"]==v.canonical[ids].tolist() and (name!="known" or r["literal"]==len(ids)))
        mark("direct",name,len(ids),r["direct_sha256"]==r["reconstructed_sha256"]
             and r["changed"]==len(ids))
    save(out/"probe.json",details)
    mark("self","shift",337,sum(r["changed"] for r in details.values())==337)
    gate.passed("bank","open",len(v.canonical))
    gate.passed("bank","classes",len(v.ids))
    gate.passed("bank","pool",len(pool))
    def finish():
        gate.finish(files=(*PINS,"probe.json"),reader=info,lexical=F638,
                    vocabulary=archive["vocabulary"],class_info=v.info)
    if not all(row["value"] for row in gate.rows):
        return finish()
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
    finish()


if __name__=="__main__":
    args = tuple(map(Path,sys.argv[2:]))
    if sys.argv[1]=="check":
        check(*args)
    else:
        require(sys.argv[1]=="verify","mode")
        verify(*args[-2:])
        sources(*args[:7])
