"""Task 00369. Audit the schedule separately, then use the unchanged vm349 writer."""
import argparse
import json
from pathlib import Path

import numpy as np

from absence_inputs import verify
import buffer_check as B
from priming_audit import require
from stream_live import save
from temper_route import prefix

PREVIOUS = "8ee96b8df6fc699ed85ac0f000132872d95ce2cdc2c5e08d37ce93c016b45e22"
SELECTION = "0b36498a112cb15b11698c848fb10bf4b9fcc11768fec70d7d359c2f7a2cdad3"
STREAM = "804bb4f24f01523e931461c95898380333a046448d28ce0be696748039fc814a"
IDLE = 4
SLOTS = np.array([IDLE,IDLE,1,2,0,3])


def retained(prior,writes):
    joined = np.r_[prior,writes]
    keep = B.ledger(joined,IDLE)["status"] == B.STORED
    extra = np.zeros_like(keep)
    for a,b,_ in B.spans(joined,IDLE):
        if a>=len(prior) and 32<=b-a<64:
            extra[a:a+8] = True
    require(not (keep & extra).any(),"Double counted a promoted block")
    return (keep | extra)[len(prior):],extra[len(prior):]


def screen(prior,writes,labels):
    keep,extra = retained(prior,writes)
    histories = np.lib.stride_tricks.sliding_window_view(np.r_[np.full(31,5),labels],32)
    safe = (histories==labels[:,None]).all(1) & (writes==SLOTS[labels])
    starts = np.r_[0,np.flatnonzero(np.diff(labels))+1,len(labels)]
    short = {str(a+1):int(keep[a:b].sum()) for a,b in zip(starts,starts[1:])
             if b-a==96 and SLOTS[labels[a]]<IDLE}
    return dict(retained=int(keep.sum()),extra=int(extra.sum()),unsafe=int((keep & ~safe).sum()),
                visits_96=short,pass_96=bool(len(short)==4 and np.count_nonzero(list(short.values()))>=3))


def route(out,repack,uneven,end):
    with np.load(verify(repack/"Cede/training.npz",PREVIOUS)) as old, \
         np.load(verify(uneven/"stream.npz",STREAM)) as stream, \
         np.load(verify(uneven/"Quarter/selection.npz",SELECTION)) as f:
        # Ground truth is available only for this trial-level veto. It cannot edit any write.
        report = screen(old["chosen"],f["writes"],stream["labels"])
        print(report,flush=True)
        (out/"timeline.json").write_text(json.dumps(report,indent=2)+"\n")
        require(report["pass_96"] and not report["unsafe"],"Failed pre-training screen")
        partial = prefix(f,end)
    folder = out/"Quarter"
    folder.mkdir(parents=True)
    save(folder/"selection.npz",partial)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","repack","uneven"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--end",type=int,choices=(6000,48000),required=True)
    route(**vars(p.parse_args()))
