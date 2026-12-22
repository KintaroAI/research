"""Task 00351. Attach a new court recording to the actual last E frames."""
import argparse
from pathlib import Path

import numpy as np
import torch

from absence_inputs import prepare,verify
from buffer_train import FRAMES
from fourth_inputs import LENGTH
from veto_route import COURT

SUCCESS = "d2fcbb3d0628f181dd6c68610f1f17be780238412daebea384219b336b462fb1"


def recording(previous,court):
    old = np.load(verify(previous/"frames.npy",FRAMES),mmap_mode="r")
    new = np.load(verify(court/"frames.npy",COURT["frames"]),mmap_mode="r")
    with np.load(verify(court/"stream.npz",SUCCESS)) as f:
        success = f["success"]
    return np.concatenate([old[-31:],new[31:]]),dict(success=success)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out","vision","discs","previous","court"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--workers",type=int,default=32)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    a.out.mkdir(parents=True,exist_ok=True)
    prepare(a.out,a.vision,a.discs,a.workers,*recording(a.previous,a.court),LENGTH)
