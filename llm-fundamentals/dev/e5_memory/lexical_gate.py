"""F638. Select training word embeddings from stored event vectors, before questions."""
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.functional import normalize
from memory_reader import Reader

from .audit import load, require
from .campaign import Setup, verify
from .drift_cases import queries, validate
from .drift_path import project, read, record
from .drift_run import projection_data
from .model import digest
from .moments import METHODS
from .moments_gate import sources as incoming_sources
from .read_cases import POSITIONS, CONST
from .read_fit import load_adapter
from .read_path import configure
from .read_scores import gate as eligible


LABELS = ("SlotFull","SlotDiagonal","SlotZero","PoolFull","SwapFull")
KINDS = ("Raw","Byte")
CELLS = ("old","new")
F637 = "feacd997718f93963fac30f75da9965f9f1d0a866b6c79d9f2a2397e087235bd"


def sources(prior,codes,books,incoming,moments):
    info = incoming_sources(prior,codes,books,incoming)
    require(digest(moments/"audit.json")==F637,"F637 changed")
    for f,h in load(moments/"audit.json")["files"].items():
        require(digest(moments/f)==h,(f,"F637 file"))
    return info


def nearest(slots,vocab,ids):
    require(torch.isfinite(slots).all().item() and (slots.norm(dim=-1)>1e-12).all().item(),
            "invalid input")
    require(len(ids)==len(vocab) and torch.all(ids[1:]>ids[:-1]).item(),"token ordering")
    return ids[(normalize(slots)@normalize(vocab).T).argmax(1)]


def lexicon(union,reader):
    tokens = torch.as_tensor(union,device="cuda")
    pool = torch.unique(tokens,sorted=True)
    variables = {j:torch.unique(tokens[:,j],sorted=True) for j in POSITIONS}
    require(len(variables[0])==len(variables[6])==32 and
            all((union[:,j]==v).all() for j,v in CONST.items()),"template")
    tables = {}
    for j,ids in {**variables,-1:pool}.items():
        words = reader.embed(ids).float()
        require(torch.equal(nearest(words,words,ids),ids),"self match")
        tables[j] = words,ids
    return tables


def select(slots,tables,pool=False):
    ids = torch.empty((len(slots),8),device=slots.device,dtype=torch.long)
    for j,value in CONST.items():
        ids[:,j] = value
    for i,j in enumerate(POSITIONS):
        ids[:,j] = nearest(slots[:,i],*tables[-1 if pool else j])
    return ids


def rotate(ids,tables):
    wrong = ids.clone()
    for j in (0,6):
        _,words = tables[j]
        position = torch.searchsorted(words,ids[:,j].contiguous())
        require(torch.equal(words[position],ids[:,j]),"unknown actor")
        wrong[:,j] = words[(position+1)%len(words)]
        require((wrong[:,j]!=ids[:,j]).all().item(),"unchanged actor")
    return wrong


def fixture():
    ids = torch.tensor([17,19])
    vocab = torch.tensor([[1.,0.],[0.,1.]])
    require(nearest(torch.ones(1,2),vocab,ids).item()==17,"cosine tie")
    return 1


def write(reader,prior,incoming,moments):
    table,train,union = projection_data(prior,incoming)
    tables = lexicon(union,reader)
    arrays = dict(train_ids=union,table=tables[-1][0].cpu().numpy())
    # Only trained weights, known vocabulary and stored vectors enter the word selection.
    soft = {}
    for method in METHODS:
        model = load_adapter(moments/method,"cuda")
        for cell in CELLS:
            for kind in KINDS:
                x = record(prior,incoming,cell,"test",kind=="Byte")
                continuous,slots = project(reader,model,table,train,x)
                key = cell+"_"+kind
                arrays[key+method+"_slots"] = slots.cpu().numpy()
                words = select(slots,tables)
                arrays[key+"Slot"+method] = words.cpu().numpy()
                if method=="Full":
                    arrays[key+"PoolFull"] = select(slots,tables,pool=True).cpu().numpy()
                    arrays[key+"SwapFull"] = rotate(words,tables).cpu().numpy()
                    if kind=="Raw":
                        soft[cell] = continuous
    return arrays,soft


@torch.no_grad()
def check(prior,codes,books,incoming,moments,qwen,out,spec):
    configure()
    out.mkdir(exist_ok=True,parents=True)
    require(not list(out.iterdir()),"fresh folder")
    gate = Setup(out,spec)
    info = sources(prior,codes,books,incoming,moments)
    reader = Reader(qwen)
    require(reader.info==info,"reader")
    gate.passed("sources","casts",2)
    gate.passed("sources","models",len(METHODS))
    gate.passed("mapping","tie",fixture())
    data,soft = write(reader,prior,incoming,moments)
    np.savez(out/"words.npz",**data)
    gate.passed("vocab","names",len(np.unique(data["train_ids"][:,0])))
    gate.passed("vocab","positions",len(POSITIONS))
    gate.passed("mapping","roundtrip",5)
    gate.passed("mapping","rotation",2)
    ref = load(moments/"test.json")["cells"]
    mapping = {}
    for cell in CELLS:
        base = ref[cell]["rows"]
        validate(base,"test",cell)
        require(eligible(base,"owner",ref[cell]["scores"]),cell)
        gate.passed("pilot",cell,len(base)//8)
        ids = np.load(prior/"test_ids.npy" if cell=="old" else incoming/"new_test_ids.npy")
        results = {}
        checked = 0
        for kind in KINDS:
            for label in LABELS:
                match = data[cell+"_"+kind+label][:,POSITIONS]==ids[:,POSITIONS]
                counts = dict(n=len(match),correct=match.sum(0).tolist(),exact=int(match.all(1).sum()))
                results[kind+label] = counts
                if label.startswith("Slot"):
                    require(counts==ref[cell]["diagnostic"][kind+label[4:]],"F637 slot recovery")
                    checked += len(match)
        mapping[cell] = results
        gate.passed("archive",cell,checked)
        rows = list(queries("test",cell))
        read(reader,rows,"RawFull",soft[cell])
        require(all(r[f]["RawFull"]==b[f]["RawFull"] for f in ("top","pred")
                    for r,b in zip(rows,base,strict=True)),"F637 decision")
        gate.passed("reference",cell,len(rows))
    gate.finish(["words.npz"],reader=info,mapping=mapping,positions=POSITIONS,
                vocabulary=len(data["table"]),reference=F637)


if __name__=="__main__":
    args = tuple(map(Path,sys.argv[2:]))
    if sys.argv[1]=="check":
        check(*args)
    else:
        require(sys.argv[1]=="verify","command")
        sources(*args[:5])
        verify(*args[-2:])
