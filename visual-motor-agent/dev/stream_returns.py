"""Supplementary read of the familiar tasks and visits after acquisition in vm-00270."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from priming_audit import load, read, require
from stream_data import schedule
from stream_live import ARMS, first_95, hits


def check(out, cache):
    visits = json.loads((out/"visits.json").read_text())
    target = load(cache, "stream")["pixels"][:, 6]
    a, b = [load(out/"Run"/arm,"live") for arm in ARMS]
    for visit in schedule():
        key = visit["kind"]
        if key not in ("A","D","O"):
            continue
        ix = slice(visit["start"], visit["stop"])
        require(torch.equal(a[ix], b[ix]), "Familiar predictions disagree")
        truth, pred = read(target[ix].numpy()), read(a[ix].numpy())
        if key == "O":
            correct = hits(truth, pred)
            print("O start", ix.start+1, "first pair", int(correct[0].sum()),
                  "first 16", int(correct[:16].sum()), "first pass", first_95(correct))
        else:
            print(key, "start", ix.start+1, "first window", int((truth[0] == pred[0]).sum()))
    for arm in ARMS:
        for k in ("R","N","S"):
            first = visits["kinds"][k]["arms"][arm]["first_95"]
            if first is None:
                print(arm, k, "no passing block")
                continue
            later = [v["arms"][arm] for v in visits["visits"] if v["kind"] == k and v["prior"] >= first]
            print(arm, k, "later visits", len(later), "missed paired cells",
                  {name:sum(v[name]["n"]-v[name]["hits"] for v in later)
                   for name in ("first_pair","first_16","full")})
    with np.load(out/"timeline.npz") as timeline:
        route = timeline["route"]
        print("Changes of prediction path", int(np.count_nonzero(np.diff(route))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "cache"):
        parser.add_argument("--"+k, type=Path, required=True)
    check(**vars(parser.parse_args()))
