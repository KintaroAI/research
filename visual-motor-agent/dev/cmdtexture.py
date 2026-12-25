"""Task 00455. Matched command lighting through frozen board vision, without resets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np
import torch

from boardvision_scores import COMMANDS
from correction_model import check_base
from manyblocks_eval import ManyReadout, load
from priming_audit import require
from ratecontrol_check import manifest, verified
import square_world as squares
from stream_live import save
from visionloop import loop


PARENT = "e9f5cb50bef93568462168c27cab434475370f953cf21aee794ee9db06774ba7"
ARMS = ("Off", "Uniform", "Speckled")
SIGMAS = (0, 25)
SAVES = (1, 2, 5, 10, 50, 100, 1000)
LEVEL = round((3*squares.ON+squares.OFF)/4)
N = 72*11


def uniform(off, actions):
    """Change only the 8×8 command square. No fractional levels in the game."""
    require(len(actions) == len(off) and np.isin(actions, COMMANDS).all(), "Unknown command")
    flat = off.copy()
    for x, code in zip(squares.X, COMMANDS, strict=True):
        flat[actions == code, :, squares.Y:squares.Y+8, x:x+8] = LEVEL
    return flat


def samples(parent):
    original = verified(parent, manifest(parent, PARENT), "samples.npz")
    with np.load(original, allow_pickle=False) as data:
        groups = {k: data[k][N:] for k in ("starts", "counts", "actions")}
        np.testing.assert_array_equal(data["starts"][:N], groups["starts"], strict=True)
        off, speckled = np.split(data["target"], 2)
        old_noisy = data["input_25"][N:]
    # Reuse the original lit noise BEFORE clipping, including at saturated pixels.
    draws = np.random.default_rng(45407).standard_normal((2, 72, 4, 64, 64), dtype=np.float32)
    noise = np.tile(draws[1], (11, 1, 1, 1))
    solid = uniform(off, groups["actions"])
    for arm, clean in zip(ARMS, (off, solid, speckled), strict=True):
        groups[arm+"_0"] = clean
        groups[arm+"_25"] = (clean+25*noise).round().clip(0, 255).astype(np.uint8)
    np.testing.assert_array_equal(groups["Speckled_25"], old_noisy, strict=True)
    return groups


def batches(arm):
    """Match vm-00439's batch sizes. Discard duplicate rows at the two group boundaries."""
    require(arm in ARMS, "Unknown lighting")
    # The 792 unlit clips were all in batches of 64. The original lit group
    # occupied 40 rows of the shared batch, 11 full batches, then 48 rows.
    remaining = N % 64 if arm == "Off" else (N-48) % 64
    if arm == "Off":
        for start in range(0, N-remaining, 64):
            yield slice(start, start+64), slice(None)
        yield slice(N-64, N), slice(-remaining, None)
    else:
        yield slice(0, 64), slice(0, remaining)
        for start in range(remaining, N, 64):
            yield slice(start, min(start+64, N)), slice(None)


def repeat(codec, data, arm, sigma, feedback=None):
    labels = data["actions"]
    ids = np.full(N, -1, np.int64) if arm == "Off" else (labels[:, None] == COMMANDS).argmax(1)
    target = data[arm+"_0"]
    images = data[f"{arm}_{sigma}"]
    snaps, traces = [], []
    start = time.monotonic()
    for batch, take in batches(arm):
        readout = ManyReadout(*(torch.from_numpy(v[batch]).cuda() for v in (target, data["starts"], ids)))
        saved, stats = loop(codec, torch.from_numpy(images[batch]).cuda(), readout,
                            saves=SAVES, feedback=feedback)
        snaps.append({i: x[take] for i, x in saved.items()})
        traces.append({k: x[:, take] for k, x in stats.items()})
        if len(snaps) % 4 == 0 or batch.stop == N:
            print(arm, sigma, sum(len(s[1]) for s in snaps), "clips in", round(time.monotonic()-start, 2), "s")
    return ({i: np.concatenate([s[i] for s in snaps]) for i in SAVES},
            {k: np.concatenate([t[k] for t in traces], axis=1) for k in traces[0]})


@torch.inference_mode()
def evaluate(out, parent):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    files = manifest(parent, PARENT)
    verified(parent, files, "Once/vision_40000.pt")
    model = load(parent, device="cuda")
    frozen = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    check_base(model, frozen)
    with np.load(out/"samples.npz", allow_pickle=False) as f:
        data = dict(f)
    for k, expected in samples(parent).items():
        np.testing.assert_array_equal(data[k], expected, strict=True)
    (out/"frames").mkdir(exist_ok=True)
    pending = []
    with ThreadPoolExecutor(3) as pool:
        for arm in ARMS:
            for sigma in SIGMAS:
                frames, trace = repeat(model, data, arm, sigma)
                check_base(model, frozen)
                require(trace["exact_frames"].shape == (1000, N), "Incomplete trace")
                if arm == "Speckled" or (arm == "Off" and sigma == 0):
                    section = slice(N, None) if arm == "Speckled" else slice(0, N)
                    path = verified(parent, files, f"trace_Once_{sigma}.npz")
                    with np.load(path, allow_pickle=False) as original:
                        for k, x in trace.items():
                            np.testing.assert_array_equal(x, original[k][:, section], strict=True)
                    print(arm, sigma, "matched vm-00439 throughout")
                pending.append(pool.submit(save, out/f"trace_{arm}_{sigma}.npz", trace))
                for step, pixels in frames.items():
                    path = out/"frames"/f"{arm}_{sigma}_{step}.npz"
                    pending.append(pool.submit(save, path, dict(frames=pixels)))
                while len(pending) > 6:
                    pending.pop(0).result()
        for job in pending:
            job.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("prepare", "loop"))
    for key in ("out", "parent"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    if args.task == "prepare":
        args.out.mkdir(exist_ok=True, parents=True)
        save(args.out/"samples.npz", samples(args.parent))
        print(N, "paired layouts per condition, solid square brightness", LEVEL)
    else:
        with torch.cuda.stream(torch.cuda.Stream()):
            evaluate(args.out, args.parent)
