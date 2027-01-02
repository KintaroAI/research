"""Evaluate or independently replay the qualified reader tasks from saved arrays."""
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from memory_reader import Reader
from .audit import load, require, save
from .campaign import verify
from .model import digest
from .read_cases import POSITIONS, queries, validate, unique, events
from .read_fit import load_adapter
from .read_path import configure, assemble, evaluate, lexical


@torch.no_grad()
def recall(out, model, split):
    """No raw text or question enters this step. The same arrays serve all tasks."""
    x = torch.as_tensor(np.load(out/(split+".npy")),device="cuda")
    table = torch.as_tensor(np.load(out/"table.npy"),device="cuda")
    train = np.load(out/"train_ids.npy")
    torch.cuda.synchronize()
    start = time.perf_counter()
    slots = model(x)
    require(torch.isfinite(slots).all().item(),"nonfinite predictions")
    soft = assemble(slots,table,train)
    torch.cuda.synchronize()
    seconds = time.perf_counter()-start
    near = assemble(lexical(slots,table,train),table,train)
    return soft,near,seconds


def diagnostic(reader, ids, soft, near):
    target = reader.embed(torch.as_tensor(ids,device="cuda"))
    vocabulary = (target == near).all(-1)
    require((target[:,[2,4,7]]==soft[:,[2,4,7]]).all().item(),"constant IDs")
    sims = F.cosine_similarity(soft.float(),target.float(),dim=-1)
    return dict(n=len(ids),correct=vocabulary[:,POSITIONS].sum(0).tolist(),
                exact=int(vocabulary.all(1).sum()),mean_cosine=sims[:,POSITIONS].mean(0).tolist())


def run(mode, e5, qwen, out, spec):
    configure()
    proof = verify(out,spec)
    require(mode in ("run","replay") and ("owner" in proof["tasks"]), "mode")
    result = out/"test.json"
    require((mode=="replay")==result.is_file(),"fresh test or existing replay required")
    model = load_adapter(out,"cuda")
    soft,near,elapsed = recall(out,model,"test")
    reader = Reader(qwen)
    require(reader.info==proof["reader"],"reader changed")
    ids = np.load(out/"test_ids.npy")
    require(unique(events("test"))==load(out/"test_events.json"),"archive drift")
    reproduction = diagnostic(reader,ids,soft,near)
    print("reconstruction",reproduction,flush=True)
    data = {}
    for task in proof["tasks"]:
        rows = list(queries("test",task))
        validate(rows,"test",task)
        data[task] = evaluate(reader,rows,ids,task,soft,near)
        if not data[task]["qualified"]:
            break
    info = dict(reconstruction=reproduction,read_seconds=elapsed,
                peak_bytes=torch.cuda.max_memory_allocated(),rows=list(data))
    if mode=="run":
        save(result,data)
        save(out/"cost.json",dict(info,sha256=digest(result)))
    else:
        earlier = load(result)
        cost = load(out/"cost.json")
        require(digest(result)==cost["sha256"] and cost["reconstruction"]==reproduction
                and data.keys()==earlier.keys(),"test changed")
        for task,r in data.items():
            for key,val in r.items():
                if key!="timing":
                    require(earlier[task][key]==val,(task,key))
        save(out/"replay.json",dict(info,sha256=digest(result)))
        print("All saved rows, best two IDs, logits, decisions and intervals reproduced.")


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
