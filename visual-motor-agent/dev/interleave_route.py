"""Task 00348. The same initially empty router on independent schedules."""
import argparse
from pathlib import Path
import shutil

import numpy as np

from absence_inputs import verify
from buffer_train import KEYS
from fresh_route import allocate,mapped,opening,schedule
import interleave_inputs as I
from priming_audit import require
from stream_live import save
import veto_route as R


def route(out,previous,parent,cal,arms,end):
    limit = R.threshold(cal)
    ticks = [t for t in I.SAVES if t<=end]
    plans = {}
    for arm in arms:
        folder = out/arm
        clips = np.load(folder/"clips.npy",mmap_mode="r")
        loss = np.load(folder/"loss.npy")
        require(loss.shape==(I.LENGTH,2) and np.isfinite(loss[31:]).all()
                and len(clips)==I.LENGTH+28,"Invalid frozen recording")
        flags = loss[:end].sum(1)>limit
        plans[arm] = allocate(clips,flags,*opening("Empty",None),ticks)
    # No labels or probe histories enter the allocator.
    shutil.copyfile(verify(previous/"letter_keys.npy",KEYS),out/"letter_keys.npy")
    extra = np.load(out/"letter_keys.npy")
    for arm,data in plans.items():
        mapped(data,parent,extra)
        save(out/arm/"selection.npz",data)
        print(arm,"committed",np.flatnonzero(data["requests"] & ~data["held"])+1,
              "roles",data["mapping"][-1],"writes",np.bincount(schedule(data),minlength=4),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","previous","parent","cal"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arms",nargs="+",choices=I.ARMS,required=True)
    p.add_argument("--end",type=int,choices=(16000,48000),required=True)
    route(**vars(p.parse_args()))
