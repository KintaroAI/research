"""Task 00334. Open Breakout histories, three private slots and a copying baseline."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import cache
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import assignment_eval as base
from folio_eval import archive
from folio_train import initial
import fourth_inputs as I
from priming_audit import require
from stream_live import save
from trace_train import original
from transition_eval import candidates
import wm_measures as W


# Scripted court fingerprints in the established court_eval order.
FRAMES = {1001: "92c048d8f6124930", 3001: "3dd9647372291766",
          3002: "419e950554bdef1b", 3003: "2ba145ff42208e5b"}
KINDS = ("ball", "paddle")
ROWS = 1024


@cache
def recording(seed):
    require(seed in FRAMES, "Expected an open Breakout recording")
    config = Path(__file__).parent/"configs"/"W1_breakout.json"
    exam = W.Exam(json.loads(config.read_text())["env"], seed=seed)
    require(exam.kind == "breakout" and W.HOLD == 2 and
            hashlib.sha256(exam.frames).hexdigest()[:16] == FRAMES[seed],
            "Changed open Breakout recording or threshold")
    e, s = exam.regular()
    np.testing.assert_array_equal(e, np.repeat(np.arange(16), 16))
    np.testing.assert_array_equal(s, np.tile(np.arange(200, 2076, 125), 16))
    return exam, e, s


@cache
def cases():
    """Return byte frames for 24 observations ending at s, then eight future ticks."""
    frames = np.empty((ROWS, 32, 64, 64), np.uint8)
    for rows, seed in zip(np.split(frames, len(FRAMES)), FRAMES, strict=True):
        exam, e, s = recording(seed)
        rows[:] = exam.frames[e[:, None], s[:, None]+np.arange(-23, 9)]
    return frames[:, :24].copy(), frames[:, 24:].copy()


def visible():
    return cases()[0]


@torch.inference_mode()
def forecasts(folder, vision, ticks, weights):
    def restore(*args):
        return candidates(weights, *args)

    # First preserve all three original probes, including the archive field order.
    base.evaluate(folder, vision, ticks, 3, restore)
    codec, net = initial(vision, "cuda")
    chunks = []
    for frames in np.split(visible(), ROWS//64):
        x = torch.from_numpy(frames).cuda()
        masked = x.clone()
        masked[:, 16:] = 0
        prefix = codec.codes(masked)[:, :4].contiguous()
        masked[:, :16] = 0
        masked[:, 16:] = x[:, 16:]
        target = codec.codes(masked)[:, 4:]
        z = codec.codes(x)
        require(torch.equal(torch.cat((prefix, target), 1), z), "Evidence crossed the split")
        chunks.append((prefix, target, x[:, 16:], z))
    for tick in ticks:
        # The existing motion layout takes +8 and one sample from the first row.
        views = restore(folder, tick, 3, len(weights))
        outputs = [base.candidate(codec, net, w, {"Discs": chunks}) for w in views]
        arrays = {k.replace("Discs", "Breakout"): np.stack([v[k] for v in outputs])
                  for k in outputs[0]}
        arrays["Breakout_choice"] = base.choose(arrays["Breakout_loss"])
        save(folder/f"extra_{tick}.npz", arrays)
        print(folder.name, tick, "Breakout forecasts saved", flush=True)


def counts(distance, found):
    """A located but displaced target counts against accuracy, without being a miss."""
    eligible = ~np.isnan(distance)
    return dict(n=int(eligible.sum()), hits=int((eligible & found & (distance <= W.HOLD)).sum()),
                misses=int((eligible & ~found).sum()))


def measure(images):
    """Pool counts across all four open recordings at the same horizon."""
    require(images.shape == (ROWS, 64, 64) and images.dtype == np.uint8, "Wrong +8 images")
    distances, detections = [], []
    for seed, batch in zip(FRAMES, np.split(images, len(FRAMES)), strict=True):
        exam, e, s = recording(seed)
        # read_things increments the start by one before inspecting the first image.
        d, f, kinds = W.read_things(exam, e, s+7, batch[:, None])
        require(tuple(kinds) == KINDS, "Wrong court objects")
        distances.append(d)
        detections.append(f)
    return {kind: counts(d, f) for kind, d, f in zip(
        KINDS, np.concatenate(distances, axis=1), np.concatenate(detections, axis=1), strict=True)}


def scores(path, key, copy):
    with np.load(path) as f:
        loss = f["Breakout_loss"]
        require(loss.shape == (3, ROWS, 2), "Wrong Breakout evidence")
        auto = base.choose(loss)
        np.testing.assert_array_equal(f["Breakout_choice"], auto, strict=True)
        pixels, sample = f["Breakout_pixels"], f["Breakout_sample"]
    require(pixels.shape == (3, ROWS, 64, 64) and sample.shape == (3, 1, 8, 64, 64),
            "Wrong Breakout forecasts")
    np.testing.assert_array_equal(sample[:, :, 7], pixels[:, :1], strict=True)
    methods = {"Key": key, "Auto": auto}
    for i, name in enumerate(base.FORCED):
        methods[name] = np.full_like(auto, i)
    result, measured = {}, {}
    for name, ids in methods.items():
        require(ids.shape == (ROWS,) and ids.dtype == np.uint8 and (ids < 3).all(),
                "Invalid Breakout choice")
        code = ids.tobytes()
        if code not in measured:
            measured[code] = measure(pixels[ids, np.arange(ROWS)])
        result[name] = dict(**measured[code], choice=np.bincount(ids, minlength=3).tolist())
    result["Copy"] = dict(**copy, choice=[])
    return result


def score(folder, ticks, workers):
    with np.load(folder/"selection.npz") as f:
        routes = {w: f[w+"_route"] for w in (*base.WORLDS, "Breakout")}
    keys = {t: {w: routes[w][I.SAVES.index(t)] for w in base.WORLDS} for t in ticks}
    base.score(folder, ticks, 3, workers, keys)
    copy = measure(visible()[:, -1])

    def one(t):
        path = folder/f"extra_{t}.npz"
        rows = scores(path, routes["Breakout"][I.SAVES.index(t)], copy)
        archive(path.with_suffix(".json"), rows, False)
        return t, rows["Key"]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for t, row in pool.map(one, ticks):
            print(folder.name, t, "Breakout", row, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "vision", "discs"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--only", choices=("eval", "score"), required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--ticks", type=int, choices=I.SAVES, nargs="+", default=I.SAVES)
    args = p.parse_args()
    if args.workers < 1 or len(set(args.ticks)) != len(args.ticks):
        p.error("Require positive workers and distinct checkpoints")
    folder = args.out/"Steady"
    if args.only == "eval":
        state, _ = original(args.discs, 960000)
        forecasts(folder, args.vision, args.ticks, state["weights"].numpy())
    else:
        score(folder, args.ticks, args.workers)
