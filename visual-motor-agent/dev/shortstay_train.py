"""Task 00369. Confirm the first eight steps of a new writer at its 32nd step."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from absence_inputs import verify
from temper_train import C,Temper,TwoRates,LIVE,SAVES,COLD,require,fit
from uneven_inputs import SEED

FRAMES = "d2f95b21be524681511193aa5a6455ecc685b5cb6323e5d08b52221b4ca0b05a"
FIRST = 8


class Early(Temper):
    @torch.no_grad()
    def updated(self,t):
        step = self.run+1
        if step not in (FIRST,C.B.BLOCK):
            return super().updated(t)
        self.run = step
        if step==C.B.BLOCK:
            self.promote()
        x,y,k = self.pending
        x.copy_(self.live.private)
        y.copy_(self.live.moments)
        k.copy_(self.live.clock)
        prior = self.bank.steps[self.resident.index(self.active)].item() if self.active in self.resident else 0
        delta = FIRST if step==FIRST else C.B.BLOCK-FIRST
        require(k.item()==prior+delta,"Wrong early promotion clock")
        v = x.cpu().numpy()
        self.ledger.append((t,self.active,C.B.signature(v,y.cpu().numpy(),k.item())))
        self.value_hashes.append(np.frombuffer(hashlib.sha256(v).digest(),np.uint8))


def train(out,vision,discs,repack,uneven,end):
    ticks = [t for t in SAVES if t<=end]
    folder = out/"Quarter"
    frames = np.load(verify(uneven/"frames.npy",FRAMES),mmap_mode="r")[:end+31].copy()
    base,source = C.original(discs,960000)
    with np.load(folder/"selection.npz") as f:
        np.testing.assert_array_equal(f["ticks"],ticks)
        writes = f["writes"]
    require(len(writes)==end,"Invalid schedule")
    codec,net = C.initial(vision,"cuda")
    learner = TwoRates(codec,net,base,"Vectors",lr=C.LR)
    session = Early(learner,repack/"Cede")
    info = C.metadata("Quarter",source,end)
    info.update(seed=SEED,resume_sha256=LIVE,saves=ticks,source_arm="Cede",block=C.B.BLOCK,
                cold_lr=COLD,first=FIRST)
    C.archive(folder/"info.json",info,False)
    fit(folder,session,base,frames,writes,ticks)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","repack","uneven"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--end",type=int,choices=(6000,48000),required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
