"""Independent CPU audit of rehearsal generated from the current D stream.

Check the inherited state, synthetic and observed loss probes, clocks and
training hashes. Use old test predictions only when auditing the open exams.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from math import isqrt
from pathlib import Path

import numpy as np
import torch

import joint_check as J
from joint_check import B, C, K, R, X, require


BASELINE = "497b87a0ad35ebf6eee90171b18bc5f42e000ddddb3e148abbfd453001e56626"


def trace(folder, episodes, stride):
    with np.load(folder/"training.npz", allow_pickle=False) as f:
        require(set(f.files) == {"losses", "sha256"}, "Wrong training fields")
        losses, hashes = f["losses"], f["sha256"]
    n = 469*episodes
    require(losses.shape == (n+J.inserted(n, stride), 2) and losses.dtype == np.float32
            and np.isfinite(losses).all() and (losses >= 0).all(), "Invalid losses")
    require(hashes.shape == (episodes, 32) and hashes.dtype == np.uint8, "Bad D episode hashes")
    return hashes, losses


def latent(teacher, history):
    """Predict four blocks using only the most recent six four-frame codes."""
    sequence = history
    for _ in range(4):
        delta = teacher.ahead_block(sequence[:, -6:])
        sequence = torch.cat([sequence, sequence[:, -1:]+delta], dim=1)
    return sequence[:, 6:]


METHODS = ("latent", "fragments")


def changes(cue):
    """Indices of the first frame showing each newly observed image."""
    return np.flatnonzero((cue[1:] != cue[:-1]).any(axis=(1, 2)))+1


def patches(frame, count):
    side = isqrt(count)
    h, w = frame.shape
    require(side*side == count and h % side == w % side == 0, "Bad token grid")
    return frame.reshape(side, h//side, side, w//side).swapaxes(1, 2).reshape(count, h//side, w//side)


@torch.inference_mode()
def fragment_map(model, teacher, cue):
    """Infer correspondences independently from one frozen forecast per episode."""
    times = changes(cue)
    require(len(times) >= 2, "Cannot infer period from fewer than two changes")
    period = int(times[-1]-times[-2])
    require(1 <= period <= model.cfg["block"], "Period outside forecast horizon")
    history = model.codes(torch.from_numpy(cue[None]))
    prediction = model.paint(history[:, -1:]+teacher.ahead_block(history))[0, period-1]
    require(torch.isfinite(prediction).all(), "Nonfinite teacher forecast")
    count = model.cfg["tokens"]
    source = patches(cue[-1], count).astype(np.float64)/255
    targets = patches(prediction.double().numpy(), count)
    indices = [np.argmin(np.square(source-patch).sum(axis=(1, 2))) for patch in targets]
    return np.array([period, *indices], dtype=np.int64)


def fragments(cue, motion):
    """At each inferred boundary, gather again from the last synthesized image."""
    times = changes(cue)
    require(len(times) > 0, "No visible change for phase")
    age = len(cue)-1-times[-1]
    period, indices = motion[0], motion[1:]
    require(0 <= age < period, "Invalid observed age")
    tiles = patches(cue[-1], len(indices))
    side = isqrt(len(indices))
    output = np.empty((32, *cue.shape[1:]), dtype=np.uint8)
    for t in range(1, 33):
        if (age+t) % period == 0:
            tiles = tiles[indices]
        output[t-1] = tiles.reshape(side, side, *tiles.shape[1:]).swapaxes(1, 2).reshape(cue.shape[1:])
    return output


@torch.inference_mode()
def rehearsal(model, teacher, cue, expected, method, sample=None, motion=None):
    """The student sees only the first three generated blocks and predicts the fourth."""
    if method == "fragments":
        frames = fragments(cue, motion)
        if sample is not None:
            with np.load(sample, allow_pickle=False) as f:
                require(set(f.files) == {"cue", "generated"}, "Invalid sample fields")
                np.testing.assert_array_equal(f["cue"], cue, strict=True)
                np.testing.assert_array_equal(f["generated"], frames, strict=True)
        C.F.loss_probe(model, frames, expected)
        return
    codes = model.codes(torch.from_numpy(cue[None]))
    generated = latent(teacher, codes)
    history, target = generated[:, :6], generated[:, 6:]
    forecast = history[:, -1:] + model.predictor.ahead_block(history)
    error = (target-forecast).square().mean()
    visible = (model.paint(target)-model.paint(forecast)).square().mean()
    np.testing.assert_allclose([error.item(), visible.item()], expected, rtol=.005, atol=2.e-7)
    if sample is not None:
        with np.load(sample, allow_pickle=False) as f:
            require(set(f.files) == {"cue", "generated"}, "Invalid sample fields")
            np.testing.assert_array_equal(f["cue"], cue, strict=True)
            pixels = f["generated"]
        require(pixels.shape == (32, 64, 64) and pixels.dtype == np.uint8, "Invalid generated frames")
        decoded = (255*model.paint(generated)[0]).round().clamp(0, 255).numpy()
        # Four autoregressive blocks can amplify CPU/GPU roundoff.
        rms = np.sqrt(np.square(decoded-pixels).reshape(4, -1).mean(axis=1))
        require(rms.max() < 1., f"Wrong first teacher prediction {rms}")


def metadata(folder, model, source, stride, lr, method):
    require(stride in (1, 2, 4) and np.isfinite(lr) and lr > 0 and method in METHODS,
            "Unsupported rehearsal configuration")
    info = json.loads((folder/"info.json").read_text())
    times = tuple(info["saves"])
    require(times in (J.TIMES, (*J.TIMES, J.CONFIRM)) and all(type(t) is int for t in times),
            "Wrong saves")
    expected = dict(mode="Pixels", seed=1, prior_updates=900480, model=model.cfg, source=source,
                    lr=lr, stride=stride, method=method, base_sha256=C.F.SHA256,
                    device="NVIDIA GeForce RTX 3090")
    for key, value in expected.items():
        require(info.get(key) == value, f"Wrong metadata for {key}")
    require(set(info) == set(expected) | {"saves", "torch", "cuda"}, "Unexpected metadata fields")
    require({p.name for p in folder.glob("*.pt")} == {f"{t}.pt" for t in times}, "Wrong checkpoints")
    require({p.name for p in folder.glob("*.npz")} == {
        "training.npz", "sample.npz", *(f"{t}.npz" for t in times)}, "Wrong archives")
    return times


def training(folder, model, discs, stride, lr, method):
    source, parent = R.parent("Reverse", None, discs)
    times = metadata(folder, model, source, stride, lr, method)
    weights, previous, prior = R.initial(folder, parent, False)
    teacher = deepcopy(model.predictor)
    torch.nn.utils.vector_to_parameters(parent["weights"], teacher.parameters())
    episodes = times[-1]//500
    if method == "fragments":
        require({p.name for p in (folder/"maps").iterdir()} == {f"{ep}.npy" for ep in range(episodes)},
                "Wrong set of episode maps")
    hashes, losses = trace(folder, episodes, stride)
    stream = hashlib.sha256()
    for ep in range(episodes):
        frames = B.frames("D", ep, None)
        digest = hashlib.sha256(frames).digest()
        require(digest == hashes[ep].tobytes(), f"Wrong D episode {ep}")
        motion = None
        if method == "fragments":
            motion = fragment_map(model, teacher, frames[:24])
            saved = np.load(folder/"maps"/f"{ep}.npy", allow_pickle=False)
            np.testing.assert_array_equal(saved, motion, strict=True, err_msg=f"Map for D episode {ep}")
        if ep*500 in times:
            torch.nn.utils.vector_to_parameters(weights, model.predictor.parameters())
            n = ep*469
            expected = losses[n+J.inserted(n, stride)]
            if n % stride:
                C.F.loss_probe(model, frames[:32].copy(), expected)
            else:
                rehearsal(model, teacher, frames[:24].copy(), expected, method,
                          folder/"sample.npz" if ep == 0 else None, motion)
        stream.update(digest)
        t = (ep+1)*500
        if t in times:
            extra = J.inserted((ep+1)*469, stride)
            weights, previous = C.checkpoint(folder, "Pixels", t, prior+extra, stream.hexdigest(), previous)
    if method == "fragments":
        print("Verified", episodes, "episode maps from one teacher call each.", flush=True)
    print("Checked", episodes*469, "D updates and", extra, "rehearsals, teacher sample,",
          "input hashes, optimizer clocks and next losses.", flush=True)
    return times


def reference(baseline, times):
    """Read only the previous open scores. No old training trace or replay IDs."""
    raw = (baseline/"summary.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == BASELINE, "Changed vm-00261 summary")
    rows = json.loads(raw)["rows"]
    return {str(t): J.percentages(rows[str(t)]) for t in times}


def decisions(out, rows, baseline, report):
    require(rows["0"]["pct"] == baseline["0"], "Different starting scores")
    first, confirmed = J.decision(rows)
    flag = out/"confirm.flag"
    if first is None:
        require(not flag.exists(), "Extension flag without a pass")
    else:
        require(flag.is_file() and flag.stat().st_size == 0, "Missing or nonempty extension flag")
    expected = dict(rows=rows, baseline=baseline, first_pass=first, confirmed=confirmed)
    require(report == expected, "Incorrect scores, baseline or decisions")


def check(out, vision, discs, baseline, stride=4, lr=7.5e-6, method="latent"):
    model = C.F.initial(vision)
    folder = out/"Run"
    times = training(folder, model, discs, stride, lr, method)
    answers, templates, codes = J.exam(model)
    rows = {}
    for t in times:
        X.restore(folder, t, model)
        images = J.archive(folder/f"{t}.npz")
        if t == 0:
            for key, other in J.archive(baseline/"Run/0.npz").items():
                np.testing.assert_array_equal(images[key], other, strict=True)
        worst = 0.
        for key in ("A", "D"):
            samples = (images[key][:, K.SAMPLE_A], images["Discs"][K.SAMPLE_MOTION],
                       images[key+"_video"], images["Discs_video"])
            worst = max(worst, K.predict(model, codes[key], samples))
        rows[str(t)] = J.recount(images, answers, templates)
        print(t, rows[str(t)]["pct"], "maximum sampled CPU RMSE", round(worst, 5), flush=True)
    decisions(out, rows, reference(baseline, times), json.loads((out/"summary.json").read_text()))
    print("Verified open forecasts, paired scores, extension and confirmation.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("out", "vision", "discs", "baseline"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--lr", type=float, default=7.5e-6)
    parser.add_argument("--method", choices=METHODS, default="latent")
    torch.set_num_threads(4)
    check(**vars(parser.parse_args()))
