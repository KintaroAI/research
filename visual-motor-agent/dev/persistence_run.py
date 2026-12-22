"""Task 00292. Replay the frozen paths on alternating periods, with one explicit oracle."""
import argparse
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from persistence_data import ROWS
from persistence_model import Gate
from stream_live import save


POLICIES = ("Four","Two","Three","One","Plain2","Plain3","Adaptive","Shuffled","Informed")


def gates():
    return (Gate(),Gate(shortcut=2),Gate(shortcut=3),Gate(1),Gate(2),Gate(3),
            Gate(shortcut=2,adaptive=True),Gate(shortcut=2,adaptive=True),Gate(shortcut=2))


def follow(model,cues,costs,threshold,diagnostic=None):
    history = np.empty((4,len(cues)),np.uint8)
    for i,cue in enumerate(cues):
        history[0,i] = model.path
        history[1,i] = model.count
        model.update(cue,*costs[i],threshold,permit=diagnostic is None or diagnostic[i])
        history[2,i] = model.allow
        history[3,i] = model.path
    return history


def trial(args):
    row,source = args
    shown = row["truth"] ^ row["noise"]
    presented = row["index"]+ROWS*shown.astype(int)
    costs = source["costs"][presented].tolist()
    result = []
    for policy,model in zip(POLICIES,gates(),strict=True):
        cues = row["shuffled"] if policy == "Shuffled" else row["right"]
        oracle = row["rapid"].tolist() if policy == "Informed" else None
        result.append(follow(model,cues.tolist(),costs,float(source["threshold"]),oracle))
    return np.stack(result,axis=1)


def run(out,workers):
    with np.load(out/"stream.npz") as f, np.load(out/"source.npz") as g:
        rows,source = dict(f),dict(g)
    tasks = [({k:v[i] for k,v in rows.items()},source) for i in range(len(rows["truth"]))]
    with get_context("fork").Pool(workers) as pool:
        log = np.stack(pool.map(trial,tasks),axis=1)
    save(out/"paths.npz",dict(zip(("route","count","short","after"),log,strict=True)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=12)
    run(**vars(p.parse_args()))
