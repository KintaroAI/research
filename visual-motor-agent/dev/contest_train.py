"""Task 00345. Two keys compete once for writable Transformer blocks."""
import argparse
from pathlib import Path
import shutil

import numpy as np
import torch

from absence_inputs import verify
from absence_train import LR,restore
import buffer_train as B
from competition_inputs import CHECKPOINT
from folio_eval import archive
from folio_train import initial
from packed_train import Contexts
from priming_audit import require
import return_inputs as I
from return_train import DIGEST
from stream_live import save
from synapse_train import metadata
from trace_train import original,group_ids
from twokeys_train import setup
import vectors_train as vectors

ARMS = ("Ranked","Reverse")
SELECTION = "460b9daf4f52c9f13751281f2c1ebd71d15e034eb71c44eed93474ce08b05bd6"


def truncated(record,end):
    n = int((record["ticks"]<=end).sum())
    require(record["ticks"][n-1]==end,"Not a saved horizon")
    result = {}
    for k in record.files:
        x = record[k]
        if k=="mapping":
            result[k] = x
        elif k in ("chosen","threshold","requests","similarity","held"):
            result[k] = x[:end]
        else:
            require(len(x)==len(record["ticks"]),"Unknown snapshot array")
            result[k] = x[:n]
    return result


def competition(groups,moments,arm):
    require(arm in ARMS and groups.shape==(moments.shape[1],) and moments.shape[0]==2
            and (moments>=0).all() and np.isin(groups,np.arange(1,9)).all(),"Bad private layout")
    mass = np.stack([moments[:,groups==i].sum(axis=1,dtype=np.float64) for i in range(1,7)],axis=1)
    require(np.isfinite(mass).all() and (mass>0).all(),"Need measured second moments for each block")
    share = mass/mass.sum(axis=1,keepdims=True)
    ratio = share[0]/share[1]
    order = np.argsort(-ratio,kind="stable")+1
    owners = np.ones((4,len(groups)),bool)
    first,other = (0,2) if arm=="Ranked" else (2,0)
    owners[first] = np.isin(groups,order[:3])
    owners[other] = np.isin(groups,order[3:])
    return dict(groups=groups,ratio=ratio,writable=owners)


class Competitor(vectors.Trainer):
    def install(self,writable,series):
        self.masks = torch.from_numpy(writable).cuda()
        self.active_mask = torch.empty_like(self.masks[0])
        self.sequence = series
        self.prior_key = -1

    def step(self,batch):
        # Only the current key is inspected. Skips never call the trainer.
        key = int(self.sequence[self.count])
        if key!=self.prior_key:
            self.active_mask.copy_(self.masks[key])
            self.prior_key = key
        return super().step(batch)

    def update(self):
        old = self.private.detach().clone()
        moments = self.moments.clone()
        losses = super().update()
        with torch.no_grad():
            # Inactive coordinates keep both moments, including during weight decay.
            self.private.copy_(torch.where(self.active_mask,self.private,old))
            self.moments.copy_(torch.where(self.active_mask[None,:],self.moments,moments))
            self.live.index_copy_(0,self.ids,self.private)
        return losses


def train(out,previous,split,start,vision,discs,three,four,arms,end):
    out.mkdir(exist_ok=True,parents=True)
    for filename,digest in (("policy.json",B.POLICY),("letter_keys.npy",B.KEYS)):
        shutil.copyfile(verify(previous/filename,digest),out/filename)
    frames = np.load(verify(previous/"frames.npy",B.FRAMES),mmap_mode="r")[:end+31].copy()
    with np.load(verify(split/"Split/selection.npz",SELECTION)) as f:
        record = truncated(f,end)
    with np.load(verify(start/"Steady/240000.npz",CHECKPOINT)) as f:
        moments = f["moments"][[0,2],1].copy()
        ids = f["indices"]
    base,source = original(discs,960000)
    for arm in arms:
        folder = out/arm
        folder.mkdir()
        save(folder/"selection.npz",record)
        old,name,last,writes = setup(out,folder,three,four,end)
        codec,net = initial(vision,"cuda")
        learner = Competitor(codec,net,base,"Vectors",lr=LR)
        np.testing.assert_array_equal(ids,learner.ids.cpu().numpy(),strict=True)
        rules = competition(group_ids(net).numpy()[ids],moments,arm)
        np.testing.assert_array_equal(rules["writable"].sum(1),[7488,15808,7488,15808])
        save(folder/"mask.npz",rules)
        learner.install(rules["writable"],record["chosen"][writes<3])
        bank = Contexts(learner,n=3)
        restore(bank,old/"48000.npz",last,DIGEST[name])
        ticks = [t for t in I.SAVES if t<=end]
        info = metadata(arm,source,end)
        info.update(seed=I.SEED,resume_sha256=DIGEST[name],saves=ticks,source_arm=name,block=B.BLOCK)
        archive(folder/"info.json",info,False)
        B.fit(folder,learner,bank,base,frames,writes,ticks)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","previous","split","start","vision","discs","three","four"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arms",nargs="+",choices=ARMS,required=True)
    p.add_argument("--end",type=int,choices=(6000,48000),required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
