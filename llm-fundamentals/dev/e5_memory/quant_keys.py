"""F658. Independent per-row Nibble encoding, prior replay and exact references."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

from . import codes, codes_audit
from .audit import load, require, save
from .codes_data import panel, pools, rank
from .growth import exact
from .model import digest


PINS = {"audit.json":"1ccae9eb45d5e2528a26a031023b42a85d45489d0fc069f9d9a3630324e37593",
        "Nibble.npz":"e58a3677eceeeedf38a98f07741eaaad8f41aa345b44d62745f009bf2530b87d",
        "ranks.npz":"f93657e3a12aff163f54deeae3f60e3b16f0df22fbe78ddc711338cdd458d645"}


def previous(work,ref,folder):
    require(all(digest(folder/f)==h for f,h in PINS.items()),"F634")
    x,q,pos,_,flat = panel(work,ref)
    payload = codes.encode(x,"Nibble",{})
    with np.load(folder/"Nibble.npz") as saved:
        require(set(saved)==set(payload) and all(np.array_equal(saved[k],payload[k]) for k in payload),
                "payload drift")
    archives = pools(x,pos,confirm=True)
    data = codes.decode(payload,"Nibble",{})
    actual,_ = rank(data,q,archives)
    with np.load(folder/"ranks.npz") as saved:
        require(np.array_equal(saved["Nibble"],actual),"F634 ranks")
    hits = (pos[:,None]==flat).any(1)
    require(hits.sum()==8154 and (pos[:,None]==actual[:,:4]).any(1)[hits].sum()==8109,
            "F634 exact retention")


def prepare(out,x):
    start = perf_counter()
    size = 4096
    parts = [codes.encode(x[i:i+size],"Nibble",{}) for i in range(0,len(x),size)]
    data = {k:np.concatenate([r[k] for r in parts]) for k in parts[0]}
    np.savez(out/"nibble.npz",**data)
    saved = out/"keys.npy"
    with np.load(out/"nibble.npz") as z:
        stored = dict(z)
    dec = np.concatenate([codes.decode({k:a[i:i+size] for k,a in stored.items()},"Nibble",{})
                          for i in range(0,len(x),size)])
    np.save(saved,dec)
    elapsed = perf_counter()-start
    keys = np.load(saved,mmap_mode="r")
    require(np.array_equal(keys,dec) and keys.flags.c_contiguous and keys.dtype==np.float32 and
            x.shape==keys.shape==(131072,768),"keys")
    codes_audit.payload("Nibble",stored,x,(None,)*4)
    for i in range(0,len(x),size):
        batch = slice(i,i+size)
        alt,book = codes_audit.decode({k:a[batch] for k,a in stored.items()},{})
        require(not book and alt.tobytes()==keys[batch].tobytes(),"independent decoder")
    cos = np.einsum("ij,ij->i",x,keys,dtype=np.float64)
    joined = np.column_stack((stored["values"],stored["scale"].view("uint8").reshape(len(x),4)))
    require(joined.shape==(len(x),388) and np.isfinite(cos).all(),"storage")
    _,counts = np.unique(joined.view("V388"),return_counts=True)
    report = dict(raw_bytes=x.nbytes,bytes=joined.nbytes,file_bytes=(out/"nibble.npz").stat().st_size,
                  distinct=len(counts),largest=int(counts.max()),minimum=float(cos.min()),
                  mean=float(cos.mean()),median=float(np.median(cos)),seconds=elapsed)
    save(out/"codec.json",report)
    print("codec",report,flush=True)
    return keys


def exhaustive(x,keys,cues,refs,out):
    """Match the published float64 reduction, independently of the graph paths."""
    rows = {}
    for name,vectors in (("Flat",x),("QFlat",keys)):
        start = perf_counter()
        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(lambda q:exact(vectors,q),cues))
        rank4 = [r["ranking"] for r in results]
        require(all(r["reads"]==len(x) for r in results),"exact work")
        if name=="Flat":
            require(rank4==[refs[len(x),i]["Flat"]["ranking"] for i in range(len(cues))],
                    "raw flat changed")
        rows[name] = dict(ranking=rank4,reads=len(cues)*len(x),seconds=perf_counter()-start)
        print(name,rows[name]["reads"],round(rows[name]["seconds"],2),flush=True)
    save(out/"exact.json",rows)
