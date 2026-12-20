"""Task 00224. Evaluate Coop alongside the frozen Dense, Fixed and Persist runs."""
import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch

import coop_model as C
import motion_eval as M
import motion_verify
from motion_eval import E, A


CONTROLS = ("Dense", "Fixed", "Persist")
RUNS = tuple(f"{arm}_s{seed}" for seed in E.W.TRAIN_SEEDS for arm in (*CONTROLS, "Coop"))
load = partial(E.load, factory=C.build, runs=C.RUNS)


def source(run, previous, motion, out):
    if run.startswith("Persist_"):
        return motion, M.load
    if run in C.RUNS:
        return out, load
    if run not in RUNS:
        raise ValueError(run)
    return previous, E.load


def timing(out, previous, motion):
    def loader(folder, run, tick, device):
        origin, build = source(run, previous, motion, folder)
        return build(origin, run, tick, device)
    E.benchmark(out, runs=RUNS, loader=loader)


def tables(out, previous, motion):
    folders = {r: source(r, previous, motion, out)[0] / r for r in RUNS}
    A.tables(out, folders=folders, comparisons=("Fixed", "Persist", "Coop"))
    for name in ("ablated.json", "summary.json"):
        combined = json.loads((out / name).read_text())
        for folder in (previous, motion):
            archived = json.loads((folder / name).read_text())
            for run in combined.keys() & archived.keys():
                np.testing.assert_equal(combined[run], archived[run])
    for seed in E.W.TRAIN_SEEDS:
        trial = combined[f"Coop_s{seed}"]
        for control in CONTROLS:
            base = combined[f"{control}_s{seed}"]
            delta = [A.mean(trial, k, "accuracy")[1]-A.mean(base, k, "accuracy")[1]
                     for k in ("novel", "old")]
            gaps = np.array([a["novel"]["accuracy"][1]-b["novel"]["accuracy"][1]
                             for a, b in zip(trial[-6:], base[-6:])])
            omit = (gaps.sum()-gaps)/5
            print("Coop minus", control, seed, "unseen, original (pp)", A.percent(delta),
                  "leave-one-save range", A.percent([omit.min(), omit.max()]),
                  "meets score criterion", delta[0]>=.02 and delta[1]>=-.02)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "previous", "motion"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--run", choices=(*C.RUNS, "latency", "tables", "verify"), required=True)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    if args.run == "latency":
        timing(args.out, args.previous, args.motion)
    elif args.run == "tables":
        tables(args.out, args.previous, args.motion)
    elif args.run == "verify":
        motion_verify.verify(args.out, runs=C.RUNS, loader=load)
    else:
        E.evaluate(args.out, args.run, loader=load)
