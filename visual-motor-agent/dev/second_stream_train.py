"""Task 00331. Repeat the writer pause on a different 48,000-frame recording."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import ongoing_train as O
from priming_audit import require
from probation_run import METHODS
from steady_train import steady

ARMS = ("All","Steady")


def records_for(prior,parent,routes):
    report = json.loads((routes/"summary.json").read_text())
    require(report["advance"],"Expected the verified provisional control")
    j = METHODS.index("Provisional")
    with np.load(routes/"routes.npz") as f,np.load(parent/"keys.npz") as cases:
        chosen = f["chosen"][0,j]
        require(chosen.shape==(47963,) and chosen.dtype==np.uint8 and (chosen<3).all(),
                "Incorrect prior decisions")
        clips = np.load(prior/"clips.npy",mmap_mode="r")
        sums,counts = O.prefixes(clips,chosen,~f["held"][0,j])
        np.testing.assert_array_equal(sums[-1],f["sums"][0,j],strict=True)
        np.testing.assert_array_equal(counts[-1],
            np.array(report["results"][0]["Provisional"]["counts"]),strict=True)
        rows = dict(chosen=chosen,sums=sums,counts=counts)
        for w in O.WORLDS:
            series = O.read(sums[1:],cases[w])
            np.testing.assert_array_equal(series[-1],f[w][0,j],strict=True)
            rows[w+"_route"] = np.concatenate((np.zeros_like(series[:1]),series))
    return rows


def mask(arm,chosen):
    require(arm in ARMS,"Unknown comparison")
    return steady(chosen) if arm=="Steady" else np.ones(len(chosen),bool)


def train(out,arm,vision,discs,rates,prior,parent,routes):
    records = records_for(prior,parent,routes)
    O.train(out,arm,vision,discs,rates,prior,parent,records=records,
            keep=mask(arm,records["chosen"]),seed=321)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","rates","prior","parent","routes"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
