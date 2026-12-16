"""Task 00196. Compare histories ending at different times for one target block.

Raw scores index exam, training seed, model, gap, object, start. Each score
reads the frame at s+8, where s is the same regular exam start for every gap.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from clip_eval import DATA, EXAMS, exam_for, fingerprint
import latent_wm as L
import regular_wm as R
import twins as TW
import wm_measures as W

ARMS = ("Eight", "Mask")
SEEDS = (1, 2)
GAPS = (0, 8, 16, 24)
SOURCES = {"discs": (161, 167), "court": (171, 177)}
STEP = 60_000
EXAMPLE = (3001, 0, 200)
BATCH = 64


def environment(world):
    file = "W1_discs.json" if world == "discs" else "W1_breakout.json"
    return json.loads(Path(__file__).with_name("configs").joinpath(file).read_text())["env"]


def source(data, world, arm):
    return data / f"exp_{SOURCES[world][ARMS.index(arm)]:05d}"


def load(data, world, arm, seed):
    folder = source(data, world, arm) / f"{arm}_s{seed}"
    path = folder / f"ckpt_{STEP:08d}.pt"
    info = json.loads((folder / "info.json").read_text())
    env = environment(world)
    if world == "discs":
        env.update(renew=500)
    cfg = dict(L.DEFAULT, tokens=16, clip=4, block=8, joint=1, wide=1)
    if arm == "Mask":
        cfg.update(perturb="mask")
    expected = dict(env=env, online=dict(steps=STEP, batch=8, watch=1), model=cfg)
    if info["seed"] != seed or info["config"] != expected:
        raise ValueError(f"Unexpected source configuration at {folder}")
    weights = path.read_bytes()
    model = (L if arm == "Eight" else R).load(io.BytesIO(weights), device="cpu")
    if model.training or model.cfg != cfg:
        raise ValueError(f"Unexpected model at {path}")
    return model, hashlib.sha256(weights).hexdigest()


@torch.inference_mode()
def forecast(model, frames, e, s, gap, batch=BATCH):
    """End real input at s-gap. Use the standard model's unaided rollout to s+8."""
    end = s - gap
    if gap not in GAPS or end.min() < 23 or s.max() + 8 >= frames.shape[1]:
        raise ValueError("Need 24 complete observations and the common eight-frame target")
    pred, still = [], []
    for j in range(0, len(e), batch):
        b = slice(j, j + batch)
        obs = torch.from_numpy(frames[e[b, None], end[b, None] + np.arange(-23, 1)])
        pred.append(model.dream(obs, gap + 8, decode="mode").numpy())
        last = model.paint(model.codes(obs[:, -4:]))[:, -1]
        still.append((255 * last).round().clamp(0, 255).byte().numpy())
    return np.concatenate(pred), np.concatenate(still)


def read(things, frames):
    """Read endpoints directly. The separate check uses W.read_things."""
    d, f = [], []
    for th in things:
        shift, gain = W.locate(frames, th)
        d.append(np.where(th["ok"], np.hypot(*shift.T), np.nan))
        f.append(th["ok"] & (gain > 0))
    return np.stack(d), np.stack(f)


def evaluate(things, target, pred, still):
    endpoint = pred[:, -1]
    dist, found = read(things, endpoint)
    zero_dist, zero_found = read(things, still)
    row = dict(dist=dist, found=found, zero_dist=zero_dist, zero_found=zero_found,
               sq=W.sq(endpoint, target), predicted=endpoint.copy(), still=still)
    food = [TW.centre(endpoint, th) for th in things if th["kind"] == "food"]
    if food:
        row["cdist"], row["cfound"], row["area"] = map(np.stack, zip(*food))
    return row


def stack(rows):
    return {key: np.stack([r[key] for r in rows]) for key in rows[0]}


def conditions(model, exam, e, s, things, target, pool):
    rows, scene = [], []
    for gap in GAPS:
        pred, still = forecast(model, exam.frames, e, s, gap)
        # For the fixed scene keep the exact frames that were scored, including the intervening rollout.
        prefix = exam.frames[e[0], s[0]-23:s[0]-gap+1]
        scene.append(np.concatenate([prefix, pred[0]]))
        rows.append(pool.submit(evaluate, things, target, pred, still))
    return dict(stack([job.result() for job in rows]), scene=np.stack(scene))


def exam_scores(exam, models, pool):
    if exam.seed not in EXAMS.values():
        raise ValueError("Only the four open exams are allowed")
    e, s = exam.regular()
    np.testing.assert_array_equal(e, np.repeat(np.arange(16), 16))
    np.testing.assert_array_equal(s, np.tile(W.STARTS, 16))
    if (e[0], s[0]) != EXAMPLE[1:]:
        raise ValueError("Unexpected scene")
    things = exam.things(e, s + 8)
    target = exam.frames[e, s + 8]
    _, course, _, kinds = W.on_course(exam, e, s - 24, 32)
    # Use the same 34 frames for every gap, including the two defining the initial step.
    pause = np.zeros(len(e), bool)
    if exam.kind == "breakout":
        pause = ~exam.state["live"][e[:, None], s[:, None] + np.arange(-25, 9)].all(1)
    outputs = stack([stack([conditions(models[seed, arm], exam, e, s, things, target, pool)
                            for arm in ARMS]) for seed in SEEDS])
    return dict(outputs, e=e, s=s, kinds=kinds, frames=fingerprint(exam), target=target,
                straight=course[..., -1], pause=pause, eligible=np.stack([th["ok"] for th in things]),
                real_scene=exam.frames[e[0], s[0]-23:s[0]+9])


def run(data, world, out):
    models, hashes = {}, []
    for seed in SEEDS:
        for arm in ARMS:
            models[seed, arm], digest = load(data, world, arm, seed)
            hashes.append(digest)
            print(world, arm, seed, digest)
    rows = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for name in EXAMS:
            rows.append(exam_scores(exam_for(environment(world), name), models, pool))
            print(world, name, rows[-1]["frames"], "complete")
    out.mkdir(exist_ok=True, parents=True)
    tmp = out / f"{world}.partial.npz"
    np.savez_compressed(tmp, **stack(rows), world=world, arms=ARMS, seeds=SEEDS, gaps=GAPS,
                        exams=tuple(EXAMS.values()), step=STEP, sources=SOURCES[world],
                        weights=np.array(hashes).reshape(len(SEEDS), len(ARMS)))
    tmp.replace(out / f"{world}.npz")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--world", choices=SOURCES, required=True)
    args = p.parse_args()
    run(args.data, args.world, args.out)
