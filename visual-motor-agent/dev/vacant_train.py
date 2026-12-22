"""Task 00336. Resume three slots and add one unused vm-00241 vector."""
import argparse
from pathlib import Path

import numpy as np
import torch

from absence_inputs import verify
from absence_train import LR
from folio_eval import archive
from folio_train import initial
import fourth_inputs as I
from packed_train import Contexts
from priming_audit import require
from trace_train import original
import vectors_train as vectors
from veto_route import COURT
from veto_train import fit, writers


@torch.no_grad()
def expand(learner,start,last):
    # The fourth row retains the base predictor's own values and AdamW state.
    bank = Contexts(learner,n=4)
    with np.load(verify(start/"Steady/240000.npz",I.CHECKPOINT)) as f:
        np.testing.assert_array_equal(learner.ids.cpu().numpy(),f["indices"],strict=True)
        for buf,k in ((bank.values,"values"),(bank.moments,"moments"),(bank.steps,"steps")):
            require(tuple(buf[:3].shape)==f[k].shape,"Wrong opening bank")
            buf[:3].copy_(torch.from_numpy(f[k]))
            np.testing.assert_array_equal(buf[:3].cpu().numpy(),f[k])
    bank.activate(last)
    bank.store(0)
    return bank


def train(out,vision,discs,start,court):
    with np.load(out/"selection.npz") as f:
        chosen = f["chosen"]
        np.testing.assert_array_equal(f["ticks"],I.SAVES)
    with np.load(verify(start/"Steady/selection.npz",I.SELECTION)) as f:
        prefix = f["chosen"]
    last = int(prefix[-1])
    frames = np.load(verify(court/"frames.npy",COURT["frames"]))
    state,source = original(discs,960000)
    codec,net = initial(vision,"cuda")
    info = dict(arm="Vacant",source=source,resume_sha256=I.CHECKPOINT,seed=I.SEED,saves=I.SAVES,
                device=torch.cuda.get_device_name(),lr=LR,private=vectors.PRIVATE,
                shared=vectors.WIDTH-vectors.PRIVATE,torch=str(torch.__version__),cuda=torch.version.cuda)
    archive(out/"info.json",info,False)
    learner = vectors.Trainer(codec,net,state,"Vectors",lr=LR)
    bank = expand(learner,start,last)
    fit(out,learner,bank,state,frames,writers(chosen,prefix,4),last,I.CHECKPOINTS)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","start","court"):
        p.add_argument("--"+k,type=Path,required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
