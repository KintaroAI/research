"""Task 00223. Same held-out inputs, detectors, ablations and timing for all three fixed gates."""
import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch

import composite_eval as E
import composite_tables as A
import motion_model as M

load = partial(E.load, factory=M.build, runs=M.RUNS)


def timing(out, previous):
    def loader(folder, run, tick, device):
        return E.load(previous, run, tick, device) if run in E.RUNS else load(folder, run, tick, device)
    E.benchmark(out, runs=E.RUNS+M.RUNS, loader=loader)


def tables(out, previous):
    folders = {run: (previous if run in E.RUNS else out) / run for run in E.RUNS+M.RUNS}
    A.tables(out, folders=folders)
    for name in ("ablated.json", "summary.json"):
        old = json.loads((previous / name).read_text())
        computed = json.loads((out / name).read_text())
        for run, expected in old.items():
            np.testing.assert_equal(computed[run], expected)
    for arm, control in (("Motion", "Fixed"), ("Persist", "Motion"), ("Persist", "Fixed"),
                         ("Motion", "Dense"), ("Persist", "Dense")):
        for seed in E.W.TRAIN_SEEDS:
            trial = computed[f"{arm}_s{seed}"]
            base = computed[f"{control}_s{seed}"]
            delta = [A.mean(trial, k, "accuracy")[1]-A.mean(base, k, "accuracy")[1]
                     for k in ("novel", "old")]
            gaps = np.array([t["novel"]["accuracy"][1]-b["novel"]["accuracy"][1]
                             for t, b in zip(trial[-6:], base[-6:])])
            omit = (gaps.sum()-gaps)/5
            print(arm, "minus", control, seed, "unseen, original (pp)", A.percent(delta), "leave-one-save range",
                  A.percent([omit.min(), omit.max()]), "meets score criterion", delta[0]>=.02 and delta[1]>=-.02)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--previous", type=Path, required=True)
    p.add_argument("--run", choices=(*M.RUNS, "latency", "tables"), required=True)
    args = p.parse_args()
    torch.use_deterministic_algorithms(True)
    if args.run == "latency":
        timing(args.out, args.previous)
    elif args.run == "tables":
        tables(args.out, args.previous)
    else:
        E.evaluate(args.out, args.run, loader=load)
