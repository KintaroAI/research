"""vm-00157. Follow up the seed difference using the existing working-exam forecasts and reader.

Regenerate 16 ticks from the saved joint models and read motion on straight paths through
tick 8. Keep the checkpoints separate, and compare with the registered position counts.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from clip_eval import H, L, STEPS, W, exam_for, fingerprint


def read(out, clips, seed):
    env = json.loads((out / f"Frame_s{seed}/info.json").read_text())["config"]["env"]
    exam = exam_for(env, "work")
    e, s = exam.regular()
    _, straight, _, kinds = W.on_course(exam, e, s, 8)
    rows = []
    for arm, root in (("Frame", out), ("Joint", clips)):
        name = f"{arm}_s{seed}"
        for step in STEPS:
            path = root / f"exams/work/{name}_{step}"
            if json.loads(path.with_suffix(".json").read_text())["frames"] != fingerprint(exam):
                raise ValueError(f"Working exam changed for {name} at {step}")
            model = L.Latent(root / name, step)
            fd, _ = W.dreams(model, exam, e, s, H)
            model.close()
            stats = W.course_part(None, exam, H=8, fd=fd)
            with np.load(path.with_suffix(".npz")) as original:
                correct = original["found"][..., :8] & (original["dist"][..., :8] <= W.HOLD)
            for k, values in stats.items():
                mask = straight & (np.array(kinds) == k)[:, None, None]
                count = (mask & correct).sum((0, 1))
                values["original_held"] = (count / mask.sum((0, 1))).tolist()
                np.testing.assert_array_equal(mask.sum((0, 1)), values["n"])
            rows.append(dict(model=name, step=step, stats=stats))
            print(name, step, flush=True)
    (out / f"motion_s{seed}.json").write_text(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--clips", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(1, 2), required=True)
    args = parser.parse_args()
    read(args.out, args.clips, args.seed)
