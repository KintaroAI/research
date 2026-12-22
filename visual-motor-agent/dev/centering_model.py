"""Task 00307. Change only the baseline before accumulating lagged channel products."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from folio_eval import archive
from priming_audit import require
import shared_vision
from spread_inputs import TAPE, VISITS, WORLDS, chunks, feature, inputs, visible
from spread_run import ORDERS, assess, read, write
from stream_live import save


METHODS = ("Global","Local","Delta")


def contrast(z):
    ref = feature(z)
    x = z.astype(np.float64).reshape(len(z),6,64,16).transpose(0,1,3,2)
    values = [ref]
    flags = [np.zeros(len(z),bool)]
    for change in (x-x.mean(1,keepdims=True),np.diff(x,axis=1)):
        a = change[:,:-1].reshape(len(z),-1,64)
        b = change[:,1:].reshape(len(z),-1,64)
        raw = (a.swapaxes(1,2) @ b).reshape(len(z),-1)
        norm = np.linalg.norm(raw,axis=-1)
        require(np.isfinite(norm).all(),"Invalid correlations")
        use = norm>0
        normalized = ref.copy()
        normalized[use] = raw[use]/norm[use,None]
        values.append(normalized)
        flags.append(~use)
    return np.stack(values),np.stack(flags)


@torch.inference_mode()
def generate(vision,tape):
    torch.use_deterministic_algorithms(True)
    codec = shared_vision.load("cpu",folder=vision)
    frames = np.load(tape,allow_pickle=False,mmap_mode="r")
    require(frames.shape==(720000,64,64) and hashlib.sha256(frames).hexdigest()==TAPE,"Wrong tape")
    offset = np.zeros((2,1632),np.uint8)
    offset[1] = np.random.default_rng(305).integers(0,7,1632)

    def encode(x):
        rows = [contrast(codec.codes(b).numpy()) for b in chunks(x)]
        return [np.concatenate(v,axis=1) for v in zip(*rows,strict=True)]

    phases = [encode(np.stack(list(inputs(frames,t)))) for t in offset]
    feats,flags = (np.stack(v) for v in zip(*phases,strict=True))
    arrays = dict(offset=offset,features=feats,features_fallback=flags)
    for w in WORLDS:
        arrays[w],arrays[w+"_fallback"] = encode(visible(w))
    return arrays


def screen(keys):
    arrays = dict(chosen=np.empty((2,6,3,1632),np.uint8))
    arrays.update({w:np.empty((2,6,3,4,keys[w].shape[1]),np.uint8) for w in WORLDS})
    blocks = np.split(np.arange(1632),np.cumsum([n for _,_,n in VISITS[:-1]]))
    results = []
    for i,phase in enumerate(keys["features"]):
        by_order = []
        for j,order in enumerate(ORDERS):
            seq = np.concatenate([blocks[b] for b in order])
            ends = set(np.cumsum([len(blocks[b]) for b in order]))
            rows = []
            for k,vectors in enumerate(phase):
                chosen,sums = write("Spread",vectors[seq],ends)
                arrays["chosen"][i,j,k] = chosen
                routes = {w:read(sums,keys[w][k]) for w in WORLDS}
                for w,route in routes.items():
                    arrays[w][i,j,k] = route
                rows.append(assess(chosen,routes,order))
            by_order.append(rows)
            print(i,order,[(r["correct"],r["longest"],r["first"],r["passed"]) for r in rows],flush=True)
        results.append(by_order)
    robust = {m:all(r[k]["passed"] for v in results for r in v) for k,m in enumerate(METHODS)}
    fallback = {m:int(keys["features_fallback"][:,k].sum()+sum(keys[w+"_fallback"][k].sum() for w in WORLDS))
                for k,m in enumerate(METHODS)}
    return arrays,dict(results=results,robust=robust,fallback=fallback)


def run(out,vision,tape):
    keys = generate(vision,tape)
    out.mkdir(parents=True,exist_ok=True)
    arrays,result = screen(keys)
    save(out/"keys.npz",keys)
    save(out/"routes.npz",arrays)
    archive(out/"summary.json",result,False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","tape"):
        p.add_argument("--"+k,type=Path,required=True)
    run(**vars(p.parse_args()))
