"""Task 00315. Fresh input orbits, motion sequence, phases and frozen probes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import cadence_tape as tapes
import cross_check
import cross_data as data
from envelope_threshold import measure
from familiarity_inputs import score
from folio_train import initial
import handoff_run
from keys_model import chunks
from priming_audit import require
import radius_inputs
from shift_train import M
from spread_inputs import feature
from stream_live import save
from trace_train import original
import transition_inputs

VISITS = (("D",15000,192),("Discs",0,480),("A",11000,480),("D",15192,480))


def check_boards():
    known = list(cross_check.C.grids())
    known.extend(data.grid(w,j) for w,n in (("A",5720),("D",8432)) for j in range(n))
    for module,n in ((handoff_run,8),(transition_inputs,32),(radius_inputs,64)):
        known.extend(module.initial(i) for i in range(n))
    orbits = {cross_check.identity(x) for x in known}
    for w,start,n in VISITS:
        if w=="Discs":
            continue
        for j in range(start,start+n):
            x = cross_check.identity(data.grid(w,j))
            require(x not in orbits,"Repeated board orbit")
            orbits.add(x)


def motion(offset,n=24):
    require(len(offset)==480 and int(max(offset))+n<=500,"Bad motion offsets")
    config = tapes.make_config(tapes.environments()["discs"],auto_reset=True)
    world = tapes.make_world(1,config,seed=315)
    frames = np.empty((len(offset),n,64,64),np.uint8)
    null = np.zeros((1,3))
    for t in range(len(offset)*500):
        obs = world.observe() if t==0 else world.step(null)[0]
        i,j = divmod(t,500)
        k = j-int(offset[i])
        if 0<=k<n:
            frames[i,k] = obs["image"][0,...,0]
    return frames


def histories(offset,discs,n=24):
    i = 0
    for w,start,length in VISITS:
        for j in range(start,start+length):
            begin = int(offset[i])
            if w=="Discs":
                yield discs[j]
            else:
                yield data.render(data.episode(w,j)[begin:begin+n])
            i += 1


@torch.inference_mode()
def run(out,vision,discs):
    require(json.loads((out/"bounds.json").read_text())==measure(discs),"Threshold changed")
    torch.use_deterministic_algorithms(True)
    check_boards()
    offset = np.random.default_rng(315).integers(0,7,1632).astype(np.uint8)
    recordings = motion(offset[192:672])
    if (out/"motion.npy").exists():
        np.testing.assert_array_equal(recordings,np.load(out/"motion.npy"),strict=True)
    else:
        np.save(out/"motion.npy",recordings)
    print("Motion tape generated",flush=True)
    x = np.stack(list(histories(offset,recordings)))
    hashes = np.stack([np.frombuffer(hashlib.sha256(h).digest(),np.uint8) for h in x])
    state,_ = original(discs,960000)
    codec,net = initial(vision,"cpu")
    M.bind(state["weights"],net.parameters())
    keys,loss = [],[]
    for b in chunks(x):
        keys.append(feature(codec.codes(b).numpy()))
        loss.append(score(codec,net,b).numpy())
    save(out/"fresh.npz",dict(offset=offset,features=np.concatenate(keys),loss=np.concatenate(loss),sha256=hashes))
    print("New observations",len(x),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs"):
        p.add_argument("--"+k,type=Path,required=True)
    run(**vars(p.parse_args()))
