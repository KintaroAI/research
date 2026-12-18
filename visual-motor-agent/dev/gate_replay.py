"""Repeat four complete vm-00191 or vm-00192 records from pixels, without looking up choices first.

Use after make choices. The full check recomputes selections for all records from
saved errors. Here we repeat both the history prediction and the selected video
forecast for a fixed subset using the standard worlds_eval scoring interface.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

import consolidation_eval as A
import worlds_eval as E


CASES = (
    ("Court", "Decay", 1, 20000, "court", "work"),
    ("Court", "Constant", 2, 2000, "discs", "spare3001"),
    ("Discs", "Decay", 2, 20000, "court", "spare3002"),
    ("Discs", "Constant", 1, 20000, "discs", "spare3003"),
)


class Replay:
    """Keep each model's original 64-start batch, even if only some rows use it."""

    def __init__(self, slow, combined):
        self.models = slow, combined
        self.log = []

    def reset(self, n):
        self.history = []

    def observe(self, frame, body, move):
        self.history.append(frame)

    @torch.inference_mode()
    def dream(self, horizon):
        assert len(self.history) == 64
        x = np.stack(self.history, axis=1)
        ago = torch.from_numpy(x[:, 32:56].copy())
        now = torch.from_numpy(x[:, 40:64].copy())
        sums = []
        for model in self.models:
            prediction = model.dream(ago, 8).numpy()
            sums.append(E.W.sq(prediction, x[:, 56:64]).sum(1).astype(np.int64))
        use = sums[1] <= sums[0]
        self.log.append(np.stack([*sums, use]))
        pixels = np.empty((len(x), horizon, 64, 64), dtype=np.uint8)
        for model, take in zip(self.models, (~use, use), strict=True):
            if take.any():
                pixels[take] = model.dream(now, horizon).numpy()[take]
        return pixels, np.zeros((len(x), horizon, 2))


def repeat(out, previous, marks, first, arm, seed, step, domain, name):
    exam = E.exam_for(A.env(domain), name)
    assert E.fingerprint(exam) == marks[domain][name]
    slow, age = ("Before", 0) if arm in ("Decay", "Ordinary") else ("Slow", step)
    fixed = A.adapter(previous, first, slow, seed, age)
    both = A.adapter(previous, first, arm, seed, step)
    try:
        replay = Replay(fixed.model, both.model)
        direct = E.score(replay, exam)
    finally:
        fixed.close()
        both.close()

    # Only after generating and detecting all predictions, open the archived readings.
    folder = out / "choices" / domain / name
    file = folder / f"{first}_{arm}_s{seed}_{step}.npz"
    before, after, use = np.concatenate(replay.log, axis=1)
    with np.load(file) as choice:
        for field, array in (("slow_sq", before), ("combined_sq", after), ("fast", use.astype(bool)),
                             ("s", direct["s"]), ("e", direct["e"])):
            np.testing.assert_array_equal(choice[field], array, err_msg=str(file))
    for model, tick, select in ((slow, age, use == 0), (arm, step, use == 1)):
        rows = A.records(previous, first, domain, model, seed, tick, marks)
        base, meta = next((p, m) for p, m in rows if m["exam"] == name)
        if not E.complete(base, meta):
            raise ValueError(base)
        with np.load(base.with_suffix(".npz")) as raw:
            for key in ("e", "s", "ticks", "kinds"):
                np.testing.assert_array_equal(direct[key], raw[key])
            np.testing.assert_array_equal(direct["sq"][select], raw["sq"][select])
            for key in ("dist", "found", "cdist", "cfound"):
                if key in direct:
                    np.testing.assert_array_equal(direct[key][:, select], raw[key][:, select])
    print("Reproduced", domain, name, file.stem, "from 256 starts", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--previous", type=Path, default=E.DATA / "exp_00190")
    p.add_argument("--mixed", type=Path, default=E.DATA / "exp_00170")
    p.add_argument("--ordinary", action="store_true", help="vm-00192 switch vs ordinary continuation")
    args = p.parse_args()
    marks = A.marks(args.mixed)
    for first, arm, seed, step, domain, name in CASES:
        repeat(args.out, args.previous, marks, first, "Ordinary" if args.ordinary else arm,
               seed, step, domain, name)
