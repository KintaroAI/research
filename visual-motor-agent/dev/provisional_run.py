"""Task 00293. Use an early forecast temporarily before changing the trusted choice."""
import argparse
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from draws_run import inputs
from persistence_data import DRAWS, PERIOD, ROWS, calendar, calibrate, cues
from persistence_model import Gate
from persistence_run import follow
from priming_audit import require
from stream_live import save


CONDITIONS = ("original","fresh","long","cross")
NAMES = ("Four","Two","Adaptive","Informed","Provisional","Shuffled")


class Provisional:
    """The trusted route still needs four wins. Only the first two need cue support."""
    def __init__(self,initial=1):
        self.trusted = Gate(initial=initial)
        self.path = initial
        self.supported = False
        self.count = 0
        self.allow = False

    def update(self,cue,frozen,spare,threshold,*,permit=True):
        base = self.trusted
        if base.streak < 2:
            self.supported = ((base.streak == 0 or self.supported) and cue == 1-base.path)
        base.update(cue,frozen,spare,threshold)
        self.allow = self.supported and base.streak in (2,3)
        self.path = 1-base.path if self.allow else base.path


def relocate(seed):
    """Keep per-period corruption counts, ignoring the locations of rule changes."""
    rng = np.random.default_rng([293,seed])
    out = np.zeros(4*PERIOD,bool)
    for j in range(4):
        sizes = rng.permutation([2]*12+[3]*12)
        # Order statistics yield a uniform weak composition of the extra space.
        slack = PERIOD-sizes.sum()-8*25
        splits = np.sort(rng.choice(slack+24,24,replace=False))
        gaps = 7+np.diff(np.r_[-1,splits,slack+24])
        i = j*PERIOD
        for size,gap in zip(sizes,gaps[:-1],strict=True):
            i += gap
            out[i:i+size] = True
            i += size
        require(i+gaps[-1] == (j+1)*PERIOD,"Incorrect perturbation layout")
    return out


def stimuli(out,prior,reference):
    live,_ = inputs(reference)
    with np.load(prior/"stream.npz") as f, np.load(prior/"source.npz") as g:
        original,source = dict(f),dict(g)
    rows = []
    for seed in range(DRAWS,2*DRAWS):
        row = calendar(seed)
        row.update(cues(seed,row,calibrate(live,seed)))
        row["duration"] = source["duration"][row["index"]]
        rows.append(row)
    fresh = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    bad = fresh["noise"]
    extended = bad | np.roll(bad,1,axis=1) | np.roll(bad,2,axis=1)
    cross = np.stack([relocate(s) for s in range(DRAWS,2*DRAWS)])
    for k,x in zip(CONDITIONS,(original,fresh,dict(fresh,noise=extended),dict(fresh,noise=cross)),strict=True):
        (out/k).mkdir(parents=True)
        save(out/k/"stream.npz",x)
    save(out/"source.npz",source)


def trial(args):
    source,row = args
    costs = source["costs"][row["index"]+ROWS*(row["truth"]^row["noise"]).astype(int)].tolist()
    models = [Gate(),Gate(shortcut=2),Gate(shortcut=2,adaptive=True),Gate(shortcut=2),
              Provisional(),Provisional()]
    result = []
    for name,model in zip(NAMES,models,strict=True):
        cue = row["shuffled"] if name=="Shuffled" else row["right"]
        diagnostic = row["rapid"].tolist() if name=="Informed" else None
        result.append(follow(model,cue.tolist(),costs,float(source["threshold"]),diagnostic))
    return np.stack(result,axis=1)


def run(out,prior,reference,workers):
    stimuli(out,prior,reference)
    with np.load(out/"source.npz") as f:
        source = dict(f)
    with get_context("fork").Pool(workers) as pool:
        for k in CONDITIONS:
            with np.load(out/k/"stream.npz") as f:
                stream = dict(f)
            tasks = [(source,{field:x[i] for field,x in stream.items()}) for i in range(DRAWS)]
            paths = np.stack(pool.map(trial,tasks),axis=1)
            trace = dict(zip(("route","count","short","after"),paths,strict=True))
            if k == "original":
                with np.load(prior/"paths.npz") as control:
                    for field,x in trace.items():
                        np.testing.assert_array_equal(x[:,:4],control[field][:,[0,1,6,8]])
            save(out/k/"paths.npz",trace)
            print(k,"complete",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","prior","reference"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=16)
    run(**vars(p.parse_args()))
