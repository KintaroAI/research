"""Task 00354. Make the established five-world decisions on a sixth stream."""
import argparse
from pathlib import Path

import numpy as np

import circuit_route as C
from competition_route import keys
from cross_data import render
from folio_eval import archive
from nearby_inputs import exam
from relative_route import read_pair
from stream_live import save


def route(out,vision,relative,parent,cal,end):
    C.route(out,relative,parent,cal,end)
    # Generate the read-only cases after all training assignments are complete.
    q = keys(vision,render(exam()["history"].reshape(896,24,16)))
    archive(out/"nearby_keys.npy",q,False)
    path = out/"Cede/selection.npz"
    with np.load(path) as f:
        data = dict(f)
    states = (data[k] for k in ("sums","counts","high","mapping"))
    data["F_route"],data["original_F_route"] = np.stack(
        [read_pair(*v,q) for v in zip(*states,strict=True)],axis=1)
    # The first selection was local to this invocation.
    path.unlink()
    save(path,data)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","relative","parent","cal"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--end",type=int,choices=(6000,48000),required=True)
    route(**vars(p.parse_args()))
