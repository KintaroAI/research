"""Task 00344. Four compact routing keys, three trainable private vectors."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from absence_inputs import verify
import buffer_train as B
import competition_inputs as E
from priming_audit import require
import return_inputs as I
from return_route import advance,previous as inherited
from stream_live import save
import veto_route as R
from veto_train import writers

MAPPING = np.array([2,1,2,0],np.uint8)


def split(first,pooled,control):
    bank = []
    for i,(old,joint,raw) in enumerate(zip(first,pooled,control,strict=True)):
        # The familiar keys stopped changing when their signatures were joined.
        np.testing.assert_array_equal(old[0]+old[2],joint[2],strict=True)
        values = np.stack((old[0],joint[1],old[2],joint[0]))
        np.testing.assert_array_equal(values,raw,strict=True)
        bank.append(values.astype(np.float32) if i==0 else values)
    require(sum(x.nbytes for x in bank)<sum(x.nbytes for x in pooled),"Excess routing storage")
    return bank


def schedule(chosen,prefix):
    # Apply the 32-proposal test before addressing a slot. Neighboring
    # prototypes can share a destination while still breaking that streak.
    return np.r_[MAPPING,np.uint8(3)][writers(chosen,prefix,4)]


def route(out,previous,start,three,four,parent,cal,end):
    out.mkdir(exist_ok=True,parents=True)
    for filename,digest in (("policy.json",B.POLICY),("letter_keys.npy",B.KEYS)):
        shutil.copyfile(verify(previous/filename,digest),out/filename)
    policy = json.loads((out/"policy.json").read_text())
    _,_,_,pooled = inherited(three,four,"Three",policy)
    _,_,prefix,control = inherited(three,four,"Four",policy)
    with np.load(verify(start/"Steady/selection.npz",E.SELECTION)) as old:
        bank = split([old[k][-1] for k in ("sums","counts","high")],pooled,control)
    loss = np.load(previous/"loss.npy",mmap_mode="r")
    clips = np.load(previous/"clips.npy",mmap_mode="r")
    require(loss.shape==(I.LENGTH,2) and np.isfinite(loss).all() and
            len(clips)==I.LENGTH+28,"Bad recording")
    flags = loss[:end].sum(axis=1)>R.threshold(cal)
    result = advance(clips,flags,*bank,int(prefix[-1]),[t for t in I.SAVES if t<=end])
    R.lookup(result,parent,{"E":np.load(out/"letter_keys.npy")})
    for world in I.WORLDS:
        name = world+"_route"
        result["raw_"+name] = result[name]
        result[name] = MAPPING[result[name]]
    result["mapping"] = MAPPING
    folder = out/"Split"
    folder.mkdir()
    save(folder/"selection.npz",result)
    print("Compact center bytes",sum(x.nbytes for x in bank)+MAPPING.nbytes,
          "writes",np.bincount(schedule(result["chosen"],prefix)),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","previous","start","three","four","parent","cal"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--end",type=int,choices=(6000,48000),required=True)
    route(**vars(p.parse_args()))
