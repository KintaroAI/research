"""Task 00353. Preserve every active and committed state across the recording seam."""
import argparse
from pathlib import Path

import numpy as np
import torch

from absence_inputs import verify
from absence_train import LR,restore
import buffer_train as B
from cede_train import fit
from circuit_inputs import SEED,SAVES
from folio_eval import archive
from folio_train import initial
from packed_train import Contexts
from priming_audit import require
from synapse_train import metadata
from trace_train import original
import vectors_train as vectors

LIVE = "0f0f923746fb8159b2b2515ba74c3eb24a53ac4fe8559e8ab4d4cfeda7fa1b7a"
SLOW = "557b1ced03de1fc03509f8a973f45f926c2e49ab0fe0bf7c105facb1d793b6a1"
PENDING = "9d30167cb46d84d5ac6f2cd53acaeca1dcc9a86d17680b7dadcd7f0e0659afca"


@torch.no_grad()
def resume(bank,relative):
    session = B.Buffer(bank)
    prior = relative/"Cede"
    with np.load(verify(prior/"pending_48000.npz",PENDING)) as p:
        active = int(p["active"])
        restore(bank,prior/"slow_48000.npz",active,SLOW)
        session.switch(active)
        session.run = int(p["run"])
        for x,k in zip(session.pending,("values","moments","step"),strict=True):
            x.copy_(torch.from_numpy(p[k]))
    live = bank.learner
    with np.load(verify(prior/"48000.npz",LIVE)) as f:
        for x,k in zip((live.private,live.moments,live.clock),("values","moments","steps"),strict=True):
            x.copy_(torch.as_tensor(f[k][active]))
        live.live.index_copy_(0,live.ids,live.private)
    require(int(live.clock.item()-bank.steps[active].item())==session.run%B.BLOCK+B.BLOCK,
            "Inconsistent pending state")
    return session


def train(out,vision,discs,relative,end):
    ticks = [t for t in SAVES if t<=end]
    frames = np.load(out/"frames.npy",mmap_mode="r")[:end+31].copy()
    base,source = original(discs,960000)
    folder = out/"Cede"
    with np.load(folder/"selection.npz") as f:
        np.testing.assert_array_equal(f["ticks"],ticks)
        writes,events = f["writes"],f["cede"]
    require(len(writes)==end and not events.any(),"Invalid continuation")
    codec,net = initial(vision,"cuda")
    learner = vectors.Trainer(codec,net,base,"Vectors",lr=LR)
    session = resume(Contexts(learner,n=3),relative)
    info = metadata("Cede",source,end)
    info.update(seed=SEED,resume_sha256=LIVE,saves=ticks,source_arm="Cede",block=B.BLOCK)
    archive(folder/"info.json",info,False)
    fit(folder,session,base,frames,writes,events,ticks)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","relative"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--end",type=int,choices=(6000,48000),required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
