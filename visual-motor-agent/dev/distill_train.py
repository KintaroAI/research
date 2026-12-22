"""Task 00346. Match a frozen old predictor on synthetic latent contexts."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import torch
import torch.nn.functional as F

from absence_inputs import verify
from absence_train import LR,restore
import buffer_train as B
from distill_stats import noise
from folio_eval import archive
from folio_train import initial
from packed_train import Contexts
from priming_audit import require
import return_inputs as I
from return_route import previous as inherited
from return_train import DIGEST
from shift_train import M
from synapse_train import metadata
from trace_train import original
import vectors_train as vectors
from veto_train import writers

ARMS = ("Raw","Roll")


def predictions(net,z):
    return z[:,-1:]+net.ahead_block(z)


def schedule(updates):
    """Count real applied steps, independently of the optimizer's rewound clock."""
    return np.flatnonzero(updates==2)[7::8]+1


@torch.no_grad()
def generate(net,z,roll):
    for _ in range(3 if roll else 0):
        y = predictions(net,z)
        z = torch.cat((z[:,2:],y),dim=1)
    return z,predictions(net,z)


def record(z,y):
    h = hashlib.sha256(z.tobytes())
    h.update(y.tobytes())
    return np.sqrt(np.mean(np.diff(z.astype(float),axis=1)**2)),np.frombuffer(h.digest(),np.uint8)


class Distill(vectors.Trainer):
    def configure(self,arm,stats,updates):
        self.roll = arm=="Roll"
        self.mean,self.std = (stats[k] for k in ("mean","std"))
        self.teacher = torch.from_numpy(stats["teacher"]).cuda()
        self.ticks = np.flatnonzero(updates<3)+1
        self.draws = set(schedule(updates))
        self.logs,self.previews = [],[]

    @torch.no_grad()
    def synthetic(self):
        index = len(self.logs)
        z = torch.from_numpy(noise(index)*self.std+self.mean).cuda()
        # Borrow the execution buffer. Restore the student's live parameters
        # before doing any differentiable work on this tick.
        self.live.index_copy_(0,self.ids,self.teacher)
        try:
            z,y = generate(self.net,z,self.roll)
        finally:
            self.live.index_copy_(0,self.ids,self.private)
        p = self.codec.paint(y)
        if index<8:
            first = [self.codec.paint(z[:,i:i+2]) for i in (0,2,4)]
            self.previews.append(torch.cat([*first,p],1)[0].mul(255).round().clamp(0,255).byte().cpu().numpy())
        return z,y,p

    def step(self,batch):
        t = int(self.ticks[self.count])
        if t not in self.draws:
            return super().step(batch)
        # Run special updates eagerly, so graph replay cannot reuse another draw.
        self.count += 1
        self.batch.copy_(batch)
        dream,target_code,target_image = self.synthetic()
        context = self.codec.codes(self.batch[:,:24])
        y = predictions(self.net,context)
        target = self.batch[:,24:]
        code = F.mse_loss(y,self.codec.codes(target))
        pixel = F.mse_loss(self.codec.paint(y),target.float()/255.)
        student = predictions(self.net,dream)
        c = F.mse_loss(student,target_code)
        p = F.mse_loss(self.codec.paint(student),target_image)
        ((code+pixel)+(c+p)).backward()
        gradient = M.flat(v.grad for v in self.net.parameters())
        self.private.grad = gradient.index_select(0,self.ids)
        self.net.zero_grad(set_to_none=True)
        self.opt.step()
        with torch.no_grad():
            self.live.index_copy_(0,self.ids,self.private)
            rms,digest = record(dream.cpu().numpy(),target_code.cpu().numpy())
            self.logs.append((t,torch.stack((c,p)).cpu().numpy(),rms,digest))
        return torch.stack((code,pixel)).detach()

    def evidence(self,folder):
        tick,loss,rms,digest = map(np.asarray,zip(*self.logs,strict=True))
        require(set(tick)==self.draws and np.isfinite(loss).all() and np.isfinite(rms).all(),
                "Missing or nonfinite synthetic objectives")
        np.savez(folder/"dreams.npz",tick=tick.astype(np.int64),loss=loss,rms=rms,sha256=digest)
        np.save(folder/"preview.npy",np.asarray(self.previews))
        print(folder.name,len(tick),"synthetic mean costs",loss.mean(0),"mean RMS",rms.mean(),flush=True)


def train(out,previous,vision,discs,three,four,arms,end):
    for filename,digest in (("policy.json",B.POLICY),("letter_keys.npy",B.KEYS)):
        shutil.copyfile(verify(previous/filename,digest),out/filename)
    original_route = verify(previous/"Three/selection.npz",B.ROUTES["Three"])
    frames = np.load(verify(previous/"frames.npy",B.FRAMES),mmap_mode="r")[:end+31].copy()
    policy = json.loads((out/"policy.json").read_text())
    old,name,prefix,_ = inherited(three,four,"Three",policy)
    with np.load(original_route) as f:
        writes = writers(f["chosen"][:end],prefix,3)
    with np.load(out/"stats.npz") as f:
        stats = dict(f)
    base,source = original(discs,960000)
    for arm in arms:
        folder = out/arm
        folder.mkdir()
        shutil.copyfile(original_route,folder/"selection.npz")
        codec,net = initial(vision,"cuda")
        learner = Distill(codec,net,base,"Vectors",lr=LR)
        bank = Contexts(learner,n=3)
        restore(bank,old/"48000.npz",int(prefix[-1]),DIGEST[name])
        np.testing.assert_array_equal(bank.values[2].cpu().numpy(),stats["teacher"],strict=True)
        learner.configure(arm,stats,writes)
        ticks = [t for t in I.SAVES if t<=end]
        info = metadata(arm,source,end)
        info.update(seed=I.SEED,resume_sha256=DIGEST[name],saves=ticks,source_arm=name,block=B.BLOCK)
        archive(folder/"info.json",info,False)
        B.fit(folder,learner,bank,base,frames,writes,ticks)
        learner.evidence(folder)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","previous","vision","discs","three","four"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arms",nargs="+",choices=ARMS,required=True)
    p.add_argument("--end",type=int,choices=(6000,48000),required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
