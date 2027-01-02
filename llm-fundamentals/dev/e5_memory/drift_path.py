"""F636. Read the same immutable records under different projection versions."""
import numpy as np
import torch

from memory_reader import START, END
from .audit import require
from .codes import decode
from .codes_audit import archive
from .drift_cases import NAMES, ORIGINAL
from .read_path import assemble, answer, lexical
from .read_scores import measures


def record(prior,out,cell,split,compact=False):
    if compact:
        require(split=="test" and cell in ("old","new"),"compact path")
        return decode(archive(out/(cell+"_byte.npz")),"Byte",{})
    return np.load(prior/"test.npy" if cell=="old" else out/f"{cell}_{split}.npy")


def scores(rows,arm):
    metrics = measures(rows,"owner",arm)
    pred = [r["pred"][arm] for r in rows]
    ties = pred.count(None)
    old = sum(w in NAMES for w in pred)
    new = sum(w in ORIGINAL for w in pred)
    correct = np.array([w==r["gold"] for w,r in zip(pred,rows,strict=True)])
    metrics.update(ties=ties,old_names=old,new_names=new,other=len(rows)-ties-old-new,
                   role_pairs=int(correct.reshape(-1,2).all(1).sum()))
    return metrics


def project(reader,model,table,train,x):
    slots = model(torch.as_tensor(x,device=table.device))
    require(torch.isfinite(slots).all().item(),"nonfinite transcription")
    return assemble(slots,table,train),slots


def diagnostic(slots,reader,train,ids):
    union = torch.as_tensor(np.unique(train),device="cuda")
    table = reader.embed(union).float()
    near = lexical(slots,table,train)
    target = reader.embed(torch.as_tensor(ids[:,[0,1,3,5,6]],device="cuda"))
    ok = (target==near).all(-1)
    return dict(correct=ok.sum(0).tolist(),exact=int(ok.all(1).sum()),n=len(ids))


def lookup(rows,arm):
    found = {}
    for r in rows:
        key = (r["address"]["Soft"],r["suffix"])
        value = (r["pred"][arm],r["top"][arm])
        require(found.setdefault(key,value)==value,(arm,"same prompt"))
    return found


def controls(rows,arm):
    same = lookup(rows,arm)
    for r in rows:
        for key in ("Fixed","Unrelated"):
            r["pred"][arm+key],r["top"][arm+key] = same[r["address"][key],r["suffix"]]


def read(reader,rows,arm,soft):
    first = reader.embed(reader.tokens([START]).expand(len(rows),-1))
    last = reader.embed(reader.tokens([r["suffix"]+END for r in rows]))
    for r in rows:
        r["address"][arm] = r["address"]["Soft"]
    result = answer(reader,rows,arm,first,last,soft)
    for r in rows:
        del r["address"][arm]
    lookup(rows,arm)
    return result


def verify_reference(rows,base,arm,old):
    for i,(r,b) in enumerate(zip(rows,base,strict=True)):
        require(all(r[k]==b[k] for k in ("event","suffix","gold")) and
                r["address"]["Soft"]==b["address"][old] and
                all(r[k][arm]==b[k][old] for k in ("pred","top")),(i,arm,"previous output"))
