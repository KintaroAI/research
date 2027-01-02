"""F651. Freeze predictions from original features and readouts before asking questions."""
from pathlib import Path
import sys

import numpy as np
import torch

from .actors_run import pin
from .audit import load,save,require
from .campaign import verify
from .drift_cases import CELLS
from .drift_path import record
from .identity_fit import audit as audit_fit
from .model import digest
from .moments import hidden
from .read_fit import load_adapter
from .vocab_gate import kinds


def select(slots,ids,table):
    """Production float32 choices must match separate double-precision cosine scores."""
    require(slots.dtype==table.dtype==np.float32 and ids.dtype==np.int64 and
            slots.shape[1:]==(2,table.shape[1]) and len(table)==len(ids) and
            len(ids)>1 and np.all(np.diff(ids)>0),"slot layout")
    x = slots.reshape(-1,table.shape[1])
    def unit(u):
        lengths = np.linalg.norm(u,axis=1)
        require(np.isfinite(lengths).all() and lengths.min()>1e-12,"invalid vector")
        return u/lengths[:,None]
    best = (unit(x)@unit(table).T).argmax(1)
    a,b = x.astype(np.float64),table.astype(np.float64)
    scores = np.einsum("ij,kj->ik",a,b)/np.sqrt(np.outer((a*a).sum(1),(b*b).sum(1)))
    order = np.argsort(-scores,axis=1,kind="stable")
    require(np.array_equal(best,order[:,0]),"ranking precision disagreement")
    gap = np.take_along_axis(scores,order[:,:2],axis=1)
    return ids[best].reshape(-1,2),float(np.min(gap[:,0]-gap[:,1]))


def predict(h,x,scale,w):
    z = np.column_stack((h[:,:-1],scale*x.astype(np.float64),h[:,-1]))
    require(w.shape==(1025,4096) and w.dtype==np.float32 and np.isfinite(w).all(),"actor weights")
    y = (z@w.astype(np.float64)).astype(np.float32)
    # Reverse block order in an independent reconstruction of the readout.
    other = (h[:,[-1]]*w[-1]+(x.astype(float)@w[256:-1])*scale+h[:,:-1]@w[:256])
    require(np.allclose(y,other,rtol=2e-6,atol=1e-8),"actor vector replay")
    return y.reshape(-1,2,2048)


def run(prior,incoming,cert,qwen,out,spec):
    proof = verify(out,spec)
    require(proof["reader"]==pin(cert) and digest(out/"pool.npz")==proof["pool_sha256"],
            "vocabulary changed")
    require(not (out/"words.npz").exists(),"fresh choices")
    torch.set_num_threads(1)
    checked = audit_fit(prior,incoming,out,spec)
    save(out/"fit_audit.json",checked)
    fit = load(out/"fit.json")
    with np.load(out/"pool.npz") as pool:
        ids,table = pool["ids"],pool["table"]
    require(len(ids)==81 and table.shape==(81,2048),"pool")
    model = load_adapter(prior,"cpu")
    good,wrong = (np.load(out/(m+".npy")) for m in ("Aligned","Deranged"))
    arrays,gaps = {},{}
    with np.load(cert/"words.npz",allow_pickle=False) as source:
        for cell in CELLS:
            for kind in kinds(cell):
                key = cell+"_"+kind
                file = (incoming/(cell+"_byte.npz") if kind=="Byte" else
                        prior/"test.npy" if cell=="old" else incoming/(cell+"_test.npy"))
                require(digest(file)==proof["signals"][key],"test vector change")
                x = record(prior,incoming,cell,"test",kind=="Byte")
                h = hidden(model,x)
                order = np.arange(len(x))
                for a,w,extra in (("Pool",good,x),("Deranged",wrong,x),("Reversed",good,x[order^2])):
                    y = predict(h,extra,fit["scale"],w)
                    words = source[key+"Pool"].copy()
                    words[:,[0,6]],gaps[key+a] = select(y,ids,table)
                    require(gaps[key+a]>0,"exact tie")
                    arrays[key+a] = words
                    if a=="Pool":
                        arrays[key+"Soft"] = y
                swap = arrays[key+"Pool"].copy()
                swap[:,[0,6]] = arrays[key+"Pool"][(order+192)%384][:,[0,6]]
                arrays[key+"Swap"] = swap
    np.savez(out/"words.npz",**arrays)
    with np.load(out/"words.npz") as f:
        require(set(f)==set(arrays) and all(np.array_equal(f[k],v) for k,v in arrays.items()),"reload")
    files = {k:digest(out/k) for k in ("words.npz","fit.json","fit_audit.json","qualification.json")}
    save(out/"selection.json",dict(files=files,gaps=gaps,comparisons=len(gaps)*384*2*81,
                                   pool_sha256=proof["pool_sha256"]))
    print("selected",len(gaps),"banks, minimum cosine gap",min(gaps.values()),flush=True)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
