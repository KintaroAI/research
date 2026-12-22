"""Task 00349. Refuse a weak read from a specialist and use an existing familiar slot."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from absence_inputs import KEYS, verify
from buffer_train import KEYS as EXTRA
from folio_eval import archive
from fresh_route import ARMS as DEVELOPMENT
from interleave_inputs import ARMS as TRANSFER
from priming_audit import require
from stream_live import save
import synapse_eval as E
from veto_route import REFUSE, MATCH


def fallback(sums,counts,high,mapping,queries):
    """Return the slot index for each history. No completed target or private forecast is needed."""
    used = counts>0
    require(((mapping==REFUSE)==~used).all() and (mapping[used]<3).all()
            and (high>=0).all() and (high<=counts).all(),"Inconsistent routing memory")
    if not used.any():
        return np.zeros(len(queries),np.uint8)
    norms = np.linalg.norm(sums,axis=1)
    require((norms[used]>0).all() and np.isfinite(queries).all(),"Invalid visual signature")
    score = (sums @ queries.T)/np.where(used,norms,1)[:,None]
    score[~used] = -np.inf
    best = score.argmax(0)
    slots = mapping[best]
    specialist = 2*high>counts
    familiar = np.unique(mapping[used & ~specialist])
    if len(familiar):
        require(len(familiar)==1,"Expected one shared familiar predictor")
        bounds = np.full(len(counts),MATCH)
        mature = specialist & (counts>=32)
        bounds[mature] = np.maximum(MATCH,norms[mature]/counts[mature]-.05)
        weak = specialist[best] & (score.max(0)<bounds[best])
        slots[weak] = familiar[0]
    return slots


def readout(memory,keys):
    results = dict(ticks=memory["ticks"])
    for w,q in keys.items():
        states = (memory[k] for k in ("sums","counts","high","mapping"))
        results[w+"_route"] = np.stack([fallback(*state,q) for state in zip(*states,strict=True)])
    return results


def evaluate(out,fresh,interleave,parent,letter,workers,arms):
    require(workers>0 and len(set(arms))==len(arms),"Invalid execution settings")
    with np.load(verify(parent/"keys.npz",KEYS)) as f:
        keys = {w:f[w] for w in E.ROWS if w!="E"}
    truth = E.targets()
    E.cross_discs.cases()  # Build the shared detection cache once, before workers start.
    for source,group in ((fresh,DEVELOPMENT),(interleave,TRANSFER)):
        names = [a for a in arms if a in group]
        if not names:
            continue
        keys["E"] = np.load(verify(source/"letter_keys.npy",EXTRA))
        for a in names:
            folder = out/a
            folder.mkdir(parents=True)
            with np.load(source/a/"selection.npz") as memory:
                save(folder/"selection.npz",readout(memory,keys))
        with np.load(out/names[0]/"selection.npz") as f:
            ticks = f["ticks"].tolist()
        _,unique,records = E.inventory(source,letter,names,ticks)
        def unpack(key):
            with np.load(source/"forecasts"/f"{key}.npz") as data:
                return E.unpack(data)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            cache = dict(zip(unique,pool.map(unpack,unique),strict=True))
        for a in names:
            routes = E.selection(out,letter,a)
            for t,key in routes.items():
                ids,original = records[a,t]
                slots = [cache[i] for i in ids]
                before = json.loads((source/a/f"score_{t}.json").read_text())
                require(E.table(slots,original,truth)==before,"Original forecasts or scores changed")
                table = E.table(slots,key,truth)
                archive(out/a/f"score_{t}.json",table,False)
                print(a,t,"nearest",before["Key"]["pct"]["joint"],"fallback",table["Key"]["pct"],
                      "suffix",table["Auto"]["pct"]["joint"],flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out","fresh","interleave","parent","letter"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--arms",nargs="+",choices=DEVELOPMENT+TRANSFER,default=DEVELOPMENT+TRANSFER)
    evaluate(**vars(p.parse_args()))
