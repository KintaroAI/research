"""After vm-00204 training, check for repeated images in the labeled forecasts.

Regenerate only the labeled path, verify the saved pixel errors and count
distinct byte images across the same four open recordings. This diagnostic
does not enter the recruitment or skill decisions.
"""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path

import numpy as np
import torch

import recruit_forecast as F


def distinct(images):
    """Count exact image identities, ignoring how often each appears."""
    return len({image.tobytes() for image in images})


@torch.inference_mode()
def compare(out, run, domain, marks):
    step = F.steps(run)[-1]
    actual, predicted = [], []
    weights = F.digests(out, run, step)
    ticks = np.array(F.TICKS)
    with closing(F.adapter(out, run, step, domain)) as model:
        for name in F.E.EXAMS:
            exam = F.exam_for(domain, name)
            if F.E.fingerprint(exam) != marks[domain][name]:
                raise ValueError("Unexpected recording")
            raw, _, _ = F.load(out, run, step, domain, name, marks, weights)
            e, s = exam.regular()
            for j in range(0, len(e), F.E.BATCH):
                part = slice(j, j+F.E.BATCH)
                frames, _ = F.E.W.dreams(model, exam, e[part], s[part], ticks[-1], warm=64)
                truth = exam.frames[e[part, None], s[part, None]+ticks]
                sq = F.E.W.sq(frames[:, ticks-1], truth)
                np.testing.assert_array_equal(sq, raw["selected"]["sq"][part])
                actual.append(truth[:, F.TICKS.index(16)].copy())
                predicted.append(frames[:, 15].copy())
    truth, forecast = np.concatenate(actual), np.concatenate(predicted)
    if truth.shape != forecast.shape or truth.shape != (1024, 64, 64):
        raise ValueError("Missing or misaligned forecasts")
    return dict(tick=step, n=len(truth), actual=distinct(truth), predicted=distinct(forecast))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mixed", type=Path, required=True)
    parser.add_argument("--run", choices=[r for r, (rule, _) in F.SPECS.items()
                                         if rule in ("Known", "Base")], required=True)
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    domains = F.ROUTES[:2] if args.run.startswith("Base") else F.ROUTES
    marks = F.marks(args.mixed)
    values = {d: compare(args.out, args.run, d, marks) for d in domains}
    (args.out / f"variation_{args.run}.json").write_text(json.dumps(values, indent=2) + "\n")
    print(args.run, values, flush=True)
