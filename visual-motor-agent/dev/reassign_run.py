"""Task 00319. Change who learns from pure and then mixed examples in the same films."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from priming_audit import require
import radius_run
from stream_live import save
from transition_eval import evaluate
from transition_inputs import FILMS, WIDTH, render
from transition_train import train

ARMS = ("Patch","Radius")


def decisions(guard,radius,labels):
    """Only Patch uses the hidden mask. Both proposals carry through the whole film."""
    pure = np.ptp(np.lib.stride_tricks.sliding_window_view(labels,32),axis=1)==0
    require(guard.shape==radius.shape==pure.shape and guard.dtype==radius.dtype==np.uint8,
            "Invalid routes")
    require((guard<3).all() and (radius<3).all(),"Update skipped")
    return np.stack([np.where(pure,radius,guard),radius])


def inputs(out,prior,full,radius):
    folder = out/"inputs"
    folder.mkdir(parents=True,exist_ok=True)
    r = radius_run.widths(full)
    with np.load(radius/"routes.npz") as f:
        np.testing.assert_array_equal(r,f["radius"],strict=True)
        reference = f["Develop"]
    changes = np.zeros(2,np.int64)
    for i in range(FILMS):
        with np.load(prior/"inputs"/f"{i}.npz") as f:
            row = dict(f)
        frames = render(row["pages"],int(row["phase"]))
        np.testing.assert_array_equal(np.frombuffer(hashlib.sha256(frames).digest(),np.uint8),
                                      row["sha256"],strict=True)
        policies = radius_run.policies(row["scores"],r)
        np.testing.assert_array_equal(policies,reference[i],strict=True)
        guard,scaled = policies[:2]
        np.testing.assert_array_equal(guard,row["choices"][0],strict=True)
        row["choices"] = decisions(guard,scaled,row["labels"])
        require(row["choices"].shape==(2,WIDTH),"Wrong length")
        patch = row["choices"][0]
        changes += [(guard!=patch).sum(),(patch!=scaled).sum()]
        save(folder/f"{i}.npz",row)
    print("Changed single-rule and mixed choices",changes.tolist(),flush=True)
    require(changes[0]==777 and changes[1]>0,"Unexpected assignment changes")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--full",type=Path,required=True)
    s = p.add_subparsers(dest="mode",required=True)
    x = s.add_parser("inputs")
    for k in ("prior","radius"):
        x.add_argument("--"+k,type=Path,required=True)
    for mode in ("train","eval","score"):
        x = s.add_parser(mode)
        x.add_argument("--arm",choices=ARMS,required=True)
        for k in ("vision","discs"):
            x.add_argument("--"+k,type=Path,required=True)
        if mode=="train":
            x.add_argument("--rates",type=Path,required=True)
        else:
            x.add_argument("--workers",type=int,default=1)
    a = p.parse_args()
    if a.mode=="inputs":
        inputs(a.out,a.prior,a.full,a.radius)
    elif a.mode=="train":
        torch.use_deterministic_algorithms(True)
        with torch.cuda.stream(torch.cuda.Stream()):
            train(a.out,a.arm,a.vision,a.discs,a.rates,arms=ARMS)
    else:
        evaluate(a.out,a.arm,a.mode,a.vision,a.discs,a.full,a.workers)
