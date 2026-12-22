"""Task 00337. A fixed importance mask on an occupied slot during a collision."""
import argparse
from pathlib import Path

import numpy as np
import torch

from absence_inputs import verify
from absence_train import LR,restore
import competition_inputs as I
from folio_eval import archive
from folio_train import initial
from packed_train import Contexts
from priming_audit import require
from trace_train import original
import vectors_train as vectors
from veto_train import fit,writers

FRAMES = "95e07de3182f52200d5b613570f83e88b2ca9d02a659f6f47560a0973eb23497"
ROUTES = "0a0e5e6acdf07c61a82be9dfc4a7b3b70a1a58848f9dc97145efbc186738783b"
SEED = 335


def fixed(arm,lengths,base,old,variance):
    require(arm in ("Ranked","Shuffled") and sum(lengths)==len(base)
            and base.shape==old.shape==variance.shape and (variance>=0).all(),
            "Invalid coordinate mask")
    score = np.abs(old.astype(np.float64)-base)*np.sqrt(variance.astype(np.float64))
    require(np.isfinite(score).all(),"Nonfinite sensitivity")
    mask = np.zeros(len(base),bool)
    rng = np.random.default_rng(SEED)
    for lo,n in zip(np.cumsum(lengths)-lengths,lengths,strict=True):
        ids = (np.argsort(-score[lo:lo+n],kind="stable") if arm=="Ranked" else rng.permutation(n))
        mask[lo+ids[:n//2]] = True
    return mask


class Protected(vectors.Trainer):
    """The matched stream trains slot two exclusively. Keep all frozen state exact."""
    @torch.no_grad()
    def protect(self,bank,frozen):
        self.frozen = torch.from_numpy(frozen).cuda()
        self.anchor = bank.values[1].clone()
        self.prior = bank.moments[1].clone()

    def update(self):
        losses = super().update()
        with torch.no_grad():
            self.private.copy_(torch.where(self.frozen,self.anchor,self.private))
            self.moments.copy_(torch.where(self.frozen[None,:],self.prior,self.moments))
            self.live.index_copy_(0,self.ids,self.private)
        return losses


def stream(letter,start,end):
    require(end in I.SAVES and end>=3000,"Unknown horizon")
    with np.load(verify(letter/"Steady/selection.npz",ROUTES)) as f:
        chosen = f["chosen"][:end]
    with np.load(verify(start/"Steady/selection.npz",I.SELECTION)) as f:
        prefix = f["chosen"]
    frames = np.load(verify(letter/"frames.npy",FRAMES),mmap_mode="r")[:end+31].copy()
    written = writers(chosen,prefix,3)
    require((written[:31]==3).all() and (written[31:]==1).all(),"Expected a single collision")
    return frames,written,int(prefix[-1])


def metadata(arm,source,end):
    return dict(arm=arm,source=source,resume_sha256=I.CHECKPOINT,seed=I.SEED,
                saves=[t for t in I.SAVES if t<=end],device=torch.cuda.get_device_name(),
                lr=LR,private=vectors.PRIVATE,shared=vectors.WIDTH-vectors.PRIVATE,
                torch=str(torch.__version__),cuda=torch.version.cuda)


def train(out,vision,discs,start,letter,arm,end):
    frames,updates,last = stream(letter,start,end)
    state,source = original(discs,960000)
    codec,net = initial(vision,"cuda")
    learner = Protected(codec,net,state,"Vectors",lr=LR)
    bank = Contexts(learner)
    restore(bank,start/"Steady/240000.npz",last,I.CHECKPOINT)
    lengths = np.array([p.numel() for p in net.parameters() if p.ndim==1],np.int64)
    # restore() has activated the last writer. Rank relative to the original base.
    base = state["weights"].numpy()[learner.ids.cpu().numpy()]
    mask = fixed(arm,lengths,base,bank.values[1].cpu().numpy(),bank.moments[1,1].cpu().numpy())
    learner.protect(bank,mask)
    folder = out/arm
    folder.mkdir(parents=True,exist_ok=False)
    np.savez(folder/"mask.npz",lengths=lengths,frozen=mask)
    archive(folder/"info.json",dict(**metadata(arm,source,end),mask_seed=SEED),False)
    fit(folder,learner,bank,state,frames,updates,last,[t for t in I.CHECKPOINTS if t<=end])


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","start","letter"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--end",type=int,choices=(6000,48000),default=6000)
    return p


if __name__=="__main__":
    p = parser()
    p.add_argument("--arm",choices=("Ranked","Shuffled"),required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
