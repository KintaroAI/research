"""Reconstruction diagnostic for vm-00197 through vm-00199, separate from forecast decisions.

On recording 1001 at the final pair of checkpoints, can each model reconstruct
the +16 target when shown the actual four frames ending there? Compare with the
archived forecast on exactly the same starts, replaying that forecast first.
Routed uses the evaluated world's half for both passes at both checkpoints.
"""
import argparse
from contextlib import closing
import json
from pathlib import Path

import numpy as np
import torch

from cadence_media import replay
import fixed_mask_eval as A
from fixed_mask_eval import E
from returns_codes import unique


@torch.inference_mode()
def reconstruct(model, frames, e, s):
    """Encode real histories for a diversity check. Repaint the true target clip separately."""
    if model.clip != 4:
        raise ValueError("Expected four-frame clips")
    histories = frames[e[:, None], s[:, None] + np.arange(-23, 1)]
    truth = frames[e[:, None], s[:, None] + np.arange(13, 17)]
    codes, pictures = [], []
    for x, y in zip(torch.from_numpy(histories).split(64), torch.from_numpy(truth).split(64), strict=True):
        z = model.codes(x)
        rec = model.paint(model.codes(y))[:, -1]
        if not (torch.isfinite(z).all() and torch.isfinite(rec).all()):
            raise ValueError("Nonfinite encoder or decoder output")
        codes.append(z.numpy())
        pictures.append((255*rec).round().clamp(0, 255).byte().numpy())
    return np.concatenate(pictures), dict(histories=unique(histories), codes=unique(np.concatenate(codes)))


def measure(exam, e, s, frame, kind):
    dist, found, kinds = E.W.read_things(exam, e, s+15, frame[:, None])
    score = E.W.hold_summary(dist, found, kinds)[kind]
    if not score["n"]:
        raise ValueError("No available targets")
    return dict(held=score["held"][0], lost=score["lost"][0], n=score["n"], pictures=unique(frame))


def inspect(root, arm, seed, last, domain, exam, marks):
    cycle = A.CYCLES[-1]
    step = A.step_at(seed, cycle, last)
    path, meta = next((p, m) for p, m in A.records(root, arm, seed, cycle, last, domain, marks)
                      if m["exam"] == "work")
    e, s = exam.regular()
    if exam.seed != 1001 or len(e) != 256 or E.fingerprint(exam) != meta["frames"]:
        raise ValueError("Unexpected recording")
    kind = E.KINDS[domain][0]
    with closing(A.adapter(root, arm, seed, step, domain=domain)) as reader:
        forecast = replay(reader, exam, e, s, path, meta)[:, 15]
        actual = measure(exam, e, s, forecast, kind)
        archived = A.read_record(path, meta, {})
        for field, key in (("n", "n"), ("held", kind), ("lost", "lost")):
            np.testing.assert_equal(actual[field], archived[key][A.TICKS.index(16)])
        frame, distinct = reconstruct(reader.model, exam.frames, e, s)
        rec = measure(exam, e, s, frame, kind)
        np.testing.assert_equal(rec["n"], actual["n"])
    return dict(arm=arm, seed=seed, step=step, last=last, target=kind, **distinct,
                forecast=actual, reconstruction=rec)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arm", choices=A.CONTROLS, required=True)
    p.add_argument("--ordinary", type=Path, default=E.DATA / "exp_00193")
    p.add_argument("--mixed", type=Path, default=E.DATA / "exp_00170")
    p.add_argument("--seed", type=int, choices=(1, 2), required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    marks = A.marks(args.mixed)
    for domain in E.DOMAINS:
        exam = E.exam_for(A.env(domain), "work")
        for arm, root in (("Ordinary", args.ordinary), (args.arm, args.out)):
            for last in E.DOMAINS:
                row = inspect(root, arm, args.seed, last, domain, exam, marks)
                print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
