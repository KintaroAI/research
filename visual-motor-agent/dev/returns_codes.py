"""Post-hoc vm-00196 diagnostic. Inspect variation at the final encoder nonlinearity.

Use only recording 1001 in each world. Replay the forecasts with the original
CPU batch and thread count and cross-check all archived pixel errors.
"""
import argparse
from contextlib import closing
import json
from pathlib import Path

import numpy as np
import torch

import returns_eval as A


def unique(rows):
    return len(np.unique(rows.reshape(len(rows), -1), axis=0))


def diagnostics(histories, logits, codes, predictions):
    if not (np.isfinite(logits).all() and np.isfinite(codes).all()):
        raise ValueError("Nonfinite encoder output")
    return dict(histories=unique(histories), logits=unique(logits), codes=unique(codes),
                predictions=unique(predictions), saturated=int((np.abs(codes)==1).sum()), total=codes.size,
                min_abs_logit=float(np.abs(logits).min()), max_abs_logit=float(np.abs(logits).max()))


@torch.inference_mode()
def inspect(out, arm, seed, exams):
    """Keep all six four-frame codes in each row. Count across both worlds together."""
    stacks = [[] for _ in range(4)]
    with closing(A.adapter(out, arm, seed, "Live", 240000)) as reader:
        for domain, exam in exams.items():
            e, s = exam.regular()
            predictions = []
            for i in range(0, len(e), 64):
                ee, ss = e[i:i+64], s[i:i+64]
                frames = exam.frames[ee[:, None], ss[:, None]+np.arange(-23, 1)]
                x = torch.from_numpy(frames)
                codes, logits = reader.model.eye(x.reshape(-1, 4, 64, 64).float()/255, raw=True)
                codes = codes.reshape(len(x), 6, -1, 4, 4)
                if not torch.equal(codes, reader.model.codes(x)):
                    raise ValueError("Different encoder path")
                f, _ = A.E.W.dreams(reader, exam, ee, ss, 32, warm=64)
                predictions.append(f[:, [7, 15, 31]])
                for stack, a in zip(stacks, (frames, logits.reshape_as(codes).numpy(), codes.numpy(), f[:, 15]),
                                    strict=True):
                    stack.append(a)
            truth = exam.frames[e[:, None], s[:, None]+np.array(A.TICKS)]
            path = out / "exams" / domain / "work" / f"{arm}_s{seed}_Live_240000.npz"
            with np.load(path) as archive:
                np.testing.assert_array_equal(archive["e"], e)
                np.testing.assert_array_equal(archive["s"], s)
                np.testing.assert_array_equal(archive["sq"], A.E.W.sq(np.concatenate(predictions), truth))
    return diagnostics(*(np.concatenate(stack) for stack in stacks))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mixed", type=Path, default=A.E.DATA / "exp_00170")
    p.add_argument("--arm", choices=A.BLOCKS, default="B100")
    a = p.parse_args()
    torch.set_num_threads(4)
    marks = A.marks(a.mixed)
    exams = {d: A.E.exam_for(A.env(d), "work") for d in A.E.DOMAINS}
    for d, exam in exams.items():
        if exam.seed != 1001 or A.E.fingerprint(exam) != marks[d]["work"] or len(exam.regular()[0]) != 256:
            raise ValueError("Wrong recording")
    for seed in (1, 2):
        print(json.dumps(dict(arm=a.arm, seed=seed, **inspect(a.out, a.arm, seed, exams)), allow_nan=False))


if __name__ == "__main__":
    main()
