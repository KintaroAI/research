"""Task 00324. A fresh stream and a counterfactual one-action interruption."""
import argparse
from pathlib import Path

import numpy as np
import torch

from folio_train import initial
from priming_audit import require
from shift_train import M
from stream_live import save
from suffix_model import costs,predict
from trace_train import original
import unbroken_inputs as B


SEED = 324
PATCH = 2500


@torch.inference_mode()
def pulse(out,vision,discs):
    with np.load(out/"stream.npz") as f:
        x,labels,pace,phase,actions = B.display(0,f["boards"][0],SEED,interrupt=True)
        require(phase==f["phase"][0] and (actions!=f["actions"][0]).sum()==1,
                "Corrupted interruption")
    # Re-encode through the end of the first piece, preserving the original
    # batch shapes. The pulse starts after frame 31 so no wrap-around row changes.
    frames = np.load(out/"frames.npy",mmap_mode="r")[:2688+31].copy()
    np.testing.assert_array_equal(frames[:31],x[:31],strict=True)
    frames[:PATCH] = x
    clips = B.encode(vision,frames,n=2688)
    with torch.no_grad():
        state,_ = original(discs,960000)
        codec,net = initial(vision,"cpu")
        M.bind(state["weights"],net.parameters())
        rows = []
        for i in range(0,2560,64):
            starts = i+np.arange(64)[:,None]
            z = torch.from_numpy(clips[starts+4*np.arange(8)])
            target = torch.from_numpy(frames[starts+np.arange(24,32)])
            rows.append(costs(*predict(codec,net,z[:,:6]),z[:,6:],target).numpy())
    loss = np.concatenate(rows)
    for name,value in (("loss",loss),("clips",clips)):
        ref = np.load(out/f"{name}.npy",mmap_mode="r")
        np.testing.assert_array_equal(value[PATCH:],ref[PATCH:len(value)],strict=True)
    require(np.isfinite(loss).all() and (loss>=0).all(),"Invalid forecasts")
    save(out/"pulse.npz",dict(frames=x,labels=labels,pace=pace,actions=actions,
                               clips=clips[:PATCH],loss=loss[:PATCH]))
    print("Interruption probes verified at the seam",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=8)
    a = p.parse_args()
    B.run(a.out,a.vision,a.discs,a.workers,seed=SEED)
    pulse(a.out,a.vision,a.discs)
