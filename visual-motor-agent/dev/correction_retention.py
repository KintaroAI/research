"""Task 00226. Frozen read of earlier and later training assignments under continued replay."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import correction_eval as A
from correction_eval import E, M, S


def exposure(starts):
    """Count only windows shown after the first assignment stops occurring live."""
    later = starts[starts[:, 0] >= 20000]
    old = later[:, 1:] < 20000
    if len(later) != 80*469 or old.shape[1] != 7:
        raise ValueError("Unexpected post-switch batch shape")
    return dict(updates=len(later), old=int(old.sum()), replay=old.size, total=later.size,
                with_old=int(old.any(1).sum()))


def rates(hit, eligible):
    """One rate per assignment, averaging the four recordings equally."""
    return (hit.sum((2, 3))/eligible.sum((2, 3))).mean(0).tolist()


def run(out, previous, seed, verify):
    folder, old = out / f"Correct_s{seed}", previous / f"Dense_s{seed}"
    base, digest = M.frozen(previous, seed, "cuda")
    exams = [E.W.exam(s, p) for s in E.W.OPEN_SEEDS for p in range(3)]
    hashes = json.loads((old / "exam.json").read_text())["inputs"]
    for j, exam in enumerate(exams):
        if E.T.C.T.digest(exam.frames) != hashes[(j//3)*6+j%3]:
            raise ValueError("Wrong recording")
    histories = [torch.from_numpy(E.observed(exam)).cuda() for exam in exams]
    with np.load(old / "forecast_60000.npz") as dense:
        valid = dense["eligible"][:, :3, :, 1]
        reference = rates(dense["hit"][:, :3, :, 1], valid)
    result = dict(exposure=exposure(np.load(folder / "replay.npy")), dense=reference, corrected={})
    for tick in (20000, *S.TICKS):
        bank = A.load(folder, seed, tick, digest, "cuda")
        images = np.stack([A.predict(base, bank, obs)[0][:, S.HORIZONS].cpu().numpy() for obs in histories])
        scores = [E.S.score(x, exam, exam.perm) for x, exam in zip(images, exams, strict=True)]
        hit = np.stack([s["hit"][:, 1] for s in scores]).reshape(valid.shape)
        np.testing.assert_array_equal(np.stack([s["eligible"][:, 1] for s in scores]).reshape(valid.shape), valid)
        S.archive(out / f"retention_s{seed}_{tick}.npz",
                  dict(images=images.reshape(4, 3, *images.shape[1:]), hit16=hit, eligible16=valid), verify)
        result["corrected"][str(tick)] = rates(hit, valid)
    result["late"] = np.mean([result["corrected"][str(t)] for t in S.TICKS], axis=0).tolist()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    readings = {str(s): run(args.out, args.previous, s, args.verify) for s in E.W.TRAIN_SEEDS}
    path = args.out / "retention.json"
    if args.verify:
        if readings != json.loads(path.read_text()):
            raise ValueError("Retention readings changed")
        print("Reproduced retention on both seeds")
    else:
        E.T.C.json_file(path, readings)
        print("Saved retention on both seeds")
