"""Task 00181. Matched perturbations of the six initial grids at 60k, CPU only.

The first four array axes are model, training seed, exam and input condition.
Distances and detections then index disc, start and horizon. Squared pixel
errors index start and horizon. Only the initial observed grids are altered.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from clip_eval import EXAMS, exam_for, fingerprint
import latent_wm as L
import regular_wm as R
import wm_measures as W


ARMS = ("Eight", "Mask", "Jitter")
SEEDS = (1, 2)
CONDITIONS = ("clean", "mask", "jitter")
TICKS = (8, 16)
STEP = 60000


def fixed_draws(exam_seed, starts):
    """One CPU draw per condition for the whole exam, independent of batching and model order."""
    draws = {"clean": None}
    for i, mode in enumerate(CONDITIONS[1:], 1):
        generator = torch.Generator().manual_seed(167_000_000 + 10 * exam_seed + i)
        draws[mode] = R.draw(mode, (starts, 6, 64, 4, 4), generator=generator)
    return draws


@torch.inference_mode()
def rollout(model, observed):
    """Predict two blocks. Carry forward the remaining four observed grids as supplied."""
    first = model.block_codes(observed)
    second = model.block_codes(torch.cat([observed[:, 2:], first], dim=1))
    frames = model.paint(torch.cat([first, second], dim=1))
    return (255 * frames).round().clamp(0, 255).byte()


@torch.inference_mode()
def forecasts(model, exam, draws, batch=64):
    """Return the two scored frames per condition from identical starts and clean encodings."""
    e, s = exam.regular()
    outputs = np.empty((len(CONDITIONS), len(e), 2, 64, 64), np.uint8)
    for start in range(0, len(e), batch):
        part = slice(start, start + batch)
        x = exam.frames[e[part, None], s[part, None] + np.arange(-23, 1)]
        z = model.history(torch.from_numpy(x))
        for i, mode in enumerate(CONDITIONS):
            observed = z if mode == "clean" else R.perturb(z, mode, draws[mode][part])
            outputs[i, part] = rollout(model, observed)[:, [7, 15]].numpy()
    return outputs


def readings(exam, frames):
    """Read each selected frame at its original time using the project reader."""
    e, s = exam.regular()
    real = exam.frames[e[:, None], s[:, None] + np.array(TICKS)]
    distances, detections = [], []
    for i, h in enumerate(TICKS):
        d, f, kinds = W.read_things(exam, e, s + h - 1, frames[:, i:i+1])
        distances.append(d)
        detections.append(f)
    dist, found = np.concatenate(distances, 2), np.concatenate(detections, 2)
    food = np.array(kinds) == "food"
    hits = (found[food] & (dist[food] <= W.HOLD)).mean((0, 1))
    np.testing.assert_array_equal(hits, W.hold_summary(dist, found, kinds)["food"]["held"])
    return dist, found, W.sq(frames, real), kinds


def models(out, baseline):
    """Require matched seeds, model settings and observations before perturbing the inputs."""
    runs = {}
    ref = json.loads((baseline / "Eight_s1/info.json").read_text())["config"]
    if any(ref["model"][k] != v for k, v in dict(clip=4, code=64, tokens=16, window=32, block=8, joint=1).items()):
        raise ValueError("Expected Eight as the single-pass reference")
    for arm in ARMS:
        module, root = (L, baseline) if arm == "Eight" else (R, out)
        config = dict(ref["model"]) if arm == "Eight" else dict(ref["model"], perturb=arm.lower())
        for seed in SEEDS:
            run = root / f"{arm}_s{seed}"
            info = json.loads((run / "info.json").read_text())
            if info["seed"] != seed or info["config"] != dict(ref, model=config):
                raise ValueError(f"{run} differs from the registered configuration")
            model = module.load(run / f"ckpt_{STEP:08d}.pt", device="cpu")
            if model.cfg != config:
                raise ValueError(f"{run} checkpoint configuration differs from its training record")
            runs[arm, seed] = model
    return runs, ref["env"]


def measure(runs, env):
    shape = (len(ARMS), len(SEEDS), len(EXAMS), len(CONDITIONS))
    dist = np.empty((*shape, 4, 256, 2))
    found = np.empty_like(dist, dtype=bool)
    sq = np.empty((*shape, 256, 2))
    marks, hashes, common = [], [], None
    for i, name in enumerate(EXAMS):
        exam = exam_for(env, name)
        e, s = exam.regular()
        if len(e) != 256:
            raise ValueError("Expected 256 regular starts")
        marks.append(fingerprint(exam))
        draws = fixed_draws(exam.seed, len(e))
        hashes.append([hashlib.sha256(draws[k].numpy()).hexdigest() for k in CONDITIONS[1:]])
        for a, arm in enumerate(ARMS):
            for j, seed in enumerate(SEEDS):
                outputs = forecasts(runs[arm, seed], exam, draws)
                for c, frames in enumerate(outputs):
                    loc = a, j, i, c
                    dist[loc], found[loc], sq[loc], kinds = readings(exam, frames)
                    if common is None:
                        common = dict(e=e, s=s, kinds=kinds)
                    for key, value in (("e", e), ("s", s), ("kinds", kinds)):
                        np.testing.assert_array_equal(common[key], value)
    return dict(**common, arms=ARMS, seeds=SEEDS, exams=tuple(EXAMS.values()), step=STEP, frames=marks,
                conditions=CONDITIONS, draw_sha256=hashes, ticks=TICKS, dist=dist, found=found, sq=sq)


def summarize(records):
    """Pool over starts and exams within each training seed before subtracting conditions."""
    food = np.asarray(records["kinds"]) == "food"
    held = records["found"] & (records["dist"] <= W.HOLD)
    accuracy = held[..., food, :, :].mean((2, 4, 5))
    rmse = np.sqrt(records["sq"].mean((2, 4)) / 64**2)
    result = {}
    for name, value in (("food", accuracy), ("rmse", rmse)):
        delta = value - value[:, :, :1]
        result[name] = value
        result[name + "_change"] = delta
        result[name + "_vs_eight"] = delta - delta[:1]
    return result


def report(scores):
    lines = [
        "# Input probe at 60k", "",
        "Each seed pools four exams. Changes subtract the same model's clean result. "
        "The columns marked vs Eight subtract Eight's change for the same seed and input. "
        "Higher food accuracy and lower pixel RMSE are better.", "",
        "| Model | Seed | Input | Tick | Food | Change (pp) | vs Eight (pp) | RMSE | Change | vs Eight |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for a, arm in enumerate(ARMS):
        for j, seed in enumerate(SEEDS):
            for c, mode in enumerate(CONDITIONS):
                for h, tick in enumerate(TICKS):
                    k = a, j, c, h
                    lines.append(f"| {arm} | {seed} | {mode} | {tick} | {scores['food'][k]:.2%} | "
                                 f"{100*scores['food_change'][k]:+.2f} | {100*scores['food_vs_eight'][k]:+.2f} | "
                                 f"{scores['rmse'][k]:.3f} | {scores['rmse_change'][k]:+.3f} | "
                                 f"{scores['rmse_vs_eight'][k]:+.3f} |")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    args = p.parse_args()
    records = measure(*models(args.out, args.baseline))
    scores = summarize(records)
    np.savez_compressed(args.out / "probe.npz", **records, **scores)
    text = report(scores)
    (args.out / "probe.md").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
