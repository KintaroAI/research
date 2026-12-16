"""vm-00157 and vm-00158. Follow up the seed difference on the working exam.

Regenerate 16 ticks from the saved joint models and read motion on straight paths through
tick 8. Keep the checkpoints separate, and compare with the registered position counts.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from clip_eval import H, L, STEPS, W, exam_for, fingerprint


def read(out, clips, seed):
    runs = (("Frame", out), ("Joint", clips)) if clips is not None else (("Swap", out), ("Eight", out))
    env = json.loads((out / f"{runs[0][0]}_s{seed}/info.json").read_text())["config"]["env"]
    exam = exam_for(env, "work")
    e, s = exam.regular()
    _, straight, _, kinds = W.on_course(exam, e, s, 8)
    rows = []
    for arm, root in runs:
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
                np.testing.assert_array_equal(values["held"], values["original_held"])
                # Travel and offsets have no meaning when the reader found no discs.
                for field in ("along", "aside", "travel", "behind", "ahead"):
                    values[field] = [x if n else None for x, n in zip(values[field], values["found"])]
            rows.append(dict(model=name, step=step, stats=stats))
            print(name, step, flush=True)
    (out / f"motion_s{seed}.json").write_text(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--clips", type=Path, help="vm-00157 with archived vm-00156 clips")
    group.add_argument("--swapped", action="store_true", help="both new vm-00158 models")
    parser.add_argument("--seed", type=int, choices=(1, 2), required=True)
    args = parser.parse_args()
    read(args.out, args.clips, args.seed)
