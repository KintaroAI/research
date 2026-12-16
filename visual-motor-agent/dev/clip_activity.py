"""vm-00158. Does the eight-frame model output different clips for different scenes?

Exploratory CPU check on frozen checkpoints. Measure variation across starts at fixed
positions, so a spatial pattern shared by every example has zero spread.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from clip_eval import DATA, L, exam_for, fingerprint, latest_closed


def spread(x):
    """Root mean variance across examples, in the tensor's original units."""
    return x.double().var(dim=0, correction=0).mean().sqrt().item()


def distinct(x):
    return len({sample.tobytes() for sample in x.numpy()})


@torch.no_grad()
def activity(model, past):
    z = model.history(past)
    last = z[:, -1:]
    pred = model.block_codes(z)
    rec = 255 * model.paint(last)
    forecast = 255 * model.paint(pred)
    return dict(code_spread=spread(last), endpoints=(last.abs() == 1).double().mean().item(),
                predicted_spread=spread(pred), rec_spread=spread(rec), forecast_spread=spread(forecast),
                rec_unique=distinct(rec.round().byte()), forecast_unique=distinct(forecast.round().byte()))


def read(out, follow):
    env = json.loads((out / "Eight_s1/info.json").read_text())["config"]["env"]
    exam = exam_for(env, "work")
    e, s = exam.regular()
    past = torch.from_numpy(exam.frames[e[:, None], s[:, None] + np.arange(-23, 1)])
    record = dict(frames=fingerprint(exam), starts=len(e), input_unique=distinct(past[:, -8:]),
                  input_spread=spread(past[:, -8:]), checkpoints=[])
    todo = [(out / f"Eight_s{seed}", step) for step in range(0, 60001, 5000) for seed in (1, 2)]
    while todo:
        ready = {run: latest_closed(run) for run in {run for run, _ in todo}} if follow else {}
        for run, step in todo.copy():
            if follow and ready[run] < max(1, step):
                continue
            model = L.load(run / f"ckpt_{step:08d}.pt", device="cpu")
            row = dict(model=run.name, step=step, **activity(model, past))
            print(json.dumps(row, allow_nan=False), flush=True)
            record["checkpoints"].append(row)
            todo.remove((run, step))
        if todo:
            time.sleep(30)
    record["checkpoints"].sort(key=lambda row: (row["step"], row["model"]))
    (out / "activity.json").write_text(json.dumps(record, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DATA / "exp_00158")
    p.add_argument("--follow", action="store_true")
    args = p.parse_args()
    read(args.out, args.follow)
