"""Task 484. Independently replay the five dream tests and frozen comparisons on CPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from cursor_check import array, require
import eight_verify as check
import longdream_verify as replay
import mazecursor_verify as game
import paired_verify as prior
from pairedbase import initial
from ratecontrol_check import exact, manifest, verified


BASELINE = "6d82180bca1e1575879da8d22e703d92b08d0cc50721cf7ffa5cf07847de1053"
PREVIOUS = "4c3d5df0c11cf542f51acb77c6d5b1c3440152df1a5d1e5299131a538358efe9"
CONTINUED = "78607ad8176619b3a1b58b98f1e68a050ad6a3064f0a33c1c60f81f79265b777"
FIXED = ("walk", "wall", "reverse", "random")
MODES = (*FIXED, "free")
DEPTHS = (1, 2, 4, 8, 16, 32)
TIMES = (12000, 24000, 36000, 48000, 60000)


def reverse_route(starts, walk, route):
    """Check that both round trips retrace the eight destinations exactly."""
    exact(route[:, :8], walk[:, :8], "First legal moves")
    exact(route[:, 16:], route[:, :16], "Second round trip")
    current = starts
    cells = [current[:, 0]]
    for a in route[:, :16].T:
        current, _, _ = game.step(current, a)
        require((current[:, 0] != cells[-1]).all(), "Stalled during round trip")
        cells.append(current[:, 0])
    exact(np.stack(cells[9:]), np.stack(cells[7::-1]), "Reverse destinations")


def inputs(root, baseline):
    data, d, lengths = prior.probes(root)
    base = verified(baseline, manifest(baseline, BASELINE), "eval/probes.npz")
    with np.load(base, allow_pickle=False) as old:
        require(set(data) == set(old) | {"reverse", "random"}, "Unexpected probe fields")
        for key in old:
            exact(data[key], old[key], "vm454 "+key)
    schedule = replay.scripts(data, d, lengths)
    reverse_route(data["starts"], data["walk"], array(data["reverse"], (288, 32), np.int8, "reverse"))
    expected = np.random.default_rng(48401).integers(4, size=(288, 32), dtype=np.int8)
    exact(data["random"], expected, "Prescribed random moves")
    return data, lengths, schedule


def checkpoints(previous, continued):
    old = manifest(previous, PREVIOUS)
    new = manifest(continued, CONTINUED)
    original = "demo/weights/1000000.npy"
    path = verified(previous, old, "Student/"+original)
    exact(np.load(path, allow_pickle=False),
          np.load(verified(previous, old, "Teacher/"+original), allow_pickle=False), "Shared handover")
    yield "Original", 0, path
    for t in reversed(TIMES):
        folder, hashes = (previous, old) if t == TIMES[0] else (continued, new)
        for arm in ("Student", "Teacher"):
            yield arm, t, verified(folder, hashes, f"{arm}/demo/weights/{1000000+t}.npy")


def horizons(rows):
    """Count only fully scored histories through h. Successful clicks end before their board."""
    good = rows["exact"] & rows["scored"]
    result = {}
    for h in DEPTHS:
        through = rows["scored"][:, :h].all(1)
        intact = good[:, :h].all(1)
        moved = rows["moved"][:, :h].sum(1)
        finish = (rows["hit"] != 0) & (rows["hit"] <= h)
        exact(through, ~finish, "Horizon eligibility")
        clean = ~(rows["scored"][:, :h] & ~good[:, :h]).any(1)
        counts = dict(eligible=int(through.sum()), exact=int(good[:, h-1].sum()),
                      prefix=int(intact.sum()), finished=int(finish.sum()),
                      clean_finishes=int((clean & finish).sum()))
        for key, mask in (("no_moves", moved == 0), ("half_moved", moved >= (h+1)//2),
                          ("all_moved", moved == h)):
            counts[key] = int(through[mask].sum())
            counts[key+"_prefix"] = int(intact[mask].sum())
        result[str(h)] = counts
    return result


def click_counts(starts, rows):
    """Classify only issued clicks. Use the prior image, including unreadable objects."""
    i, j = np.where(rows["actions"] == 4)
    before = starts[i].copy()
    later = j > 0
    before[later] = rows["decoded"][i[later], j[later]-1]
    seen = (before[:, :2] >= 0).all(1)
    on_goal = before[:, 0] == before[:, 1]
    success = rows["hit"][i] == j+1
    return dict(issued=len(i), true_positive=int((seen & on_goal & success).sum()),
                false_positive=int((seen & on_goal & ~success).sum()),
                true_negative=int((seen & ~on_goal & ~success).sum()),
                false_negative=int((seen & ~on_goal & success).sum()),
                unreadable_hit=int((~seen & success).sum()), unreadable_miss=int((~seen & ~success).sum()))


def guide(horizon, n):
    return max((int(h) for h, v in horizon.items() if v["eligible"] == n
                and 10*v["prefix"] >= 9*n), default=0)


def mode_check(folder, data, lengths, digest, mode):
    rows = check.load(folder/(mode+".npz"))
    samples = []
    call = 0

    def sample(history, predicted):
        nonlocal call
        t = call//(2 if mode == "free" else 1)+1
        if t in DEPTHS:
            samples.append((history.copy(), predicted.copy()))
        call += 1

    summary = replay.check_mode(data, mode, rows, lengths, digest, sample)
    summary["horizon"] = horizons(rows)
    compact = dict(totals=summary["totals"], horizon=summary["horizon"],
                   guide90=guide(summary["horizon"], len(lengths)))
    if mode == "free":
        compact["clicks"] = click_counts(data["starts"], rows)
    return summary, compact, rows["exact"], samples


def sample_cpu(codec, net, weights, samples):
    xs, ys = (np.concatenate(parts) for parts in zip(*samples, strict=True))
    largest = 0
    for begin in range(0, len(xs), 16):
        batch = slice(begin, begin+16)
        forecasts, _ = check.predict(codec, net, weights, xs[batch])
        largest = max(largest, check.close_pixels(forecasts[:, :1], ys[batch], "dream forecast"))
    return largest


def paired(left, right):
    """Count common intact prefixes, including paths that fail and later recover."""
    result = {}
    for h in DEPTHS:
        a = left[:, :h].all(1)
        b = right[:, :h].all(1)
        categories = np.bincount(2*a+b, minlength=4)
        result[str(h)] = dict(zip(("neither", "gained", "lost", "both"), categories.tolist()))
    return result


def contrasts(exact_boards):
    pairs = [(f"Student/{t}", f"Teacher/{t}") for t in TIMES]
    for arm in ("Student", "Teacher"):
        start, finish = f"{arm}/12000", f"{arm}/60000"
        pairs.extend([("Original/0", start), ("Original/0", finish), (start, finish)])
    return {a+"->"+b: {k: paired(exact_boards[a][k], exact_boards[b][k]) for k in FIXED}
            for a, b in pairs}


def snapshot(pool, root, data, lengths, schedule, codec, net, arm, tick, path):
    folder = root/arm/str(tick)
    weights = array(np.load(path, allow_pickle=False), (check.WIDTH,), np.float32, "weights")
    require(np.isfinite(weights).all(), "Nonfinite predictor")
    digest = check.digest(weights)
    report = dict(arm=arm, tick=tick, games=len(lengths), schedule=schedule)
    models, exact_boards, samples = {}, {}, []
    # Hashing all full-length inputs dominates the audit. Only array operations
    # and archive reads run in parallel. The predictor stays on one CPU thread.
    checks = {mode: pool.submit(mode_check, folder, data, lengths, digest, mode) for mode in MODES}
    for mode, job in checks.items():
        report[mode], models[mode], correct, selected = job.result()
        if mode in FIXED:
            exact_boards[mode] = correct
        samples.extend(selected)
    require(report == json.loads((folder/"summary.json").read_text()),
            f"Incorrect step, terminal or horizon counts at {arm}/{tick}")
    error = sample_cpu(codec, net, weights, samples)
    print(arm, tick, "verified all five trajectories and histories,", len(samples),
          "CPU forecasts, largest gray-level difference", error, flush=True)
    return models, exact_boards


@torch.inference_mode()
def verify(out, previous, continued, baseline, vision):
    sources = list(checkpoints(previous, continued))
    cfg = json.loads((out/"config.json").read_text())
    expected = dict(previous=PREVIOUS, continued=CONTINUED, baseline=BASELINE,
                    modes=list(MODES), seed=48401, horizons=list(DEPTHS))
    require(all(cfg[k] == v for k, v in expected.items()), "Unexpected setup")
    cases = cfg["checkpoints"]
    require(len(cases) == len(sources) and set(map(tuple, cases)) == {(a, t) for a, t, _ in sources}
            and cases[:2] == [["Student", 60000], ["Teacher", 60000]], "Wrong checkpoints")
    root = out/"eval"
    data, lengths, schedule = inputs(root, baseline)
    codec, net = initial(vision, "cpu")
    require(all(not m.training and not any(p.requires_grad for p in m.parameters()) for m in (codec, net)),
            "Expected frozen vision and predictor")
    models, exact_boards = {}, {}
    with ThreadPoolExecutor(max_workers=len(MODES)) as pool:
        for arm, tick, path in sources:
            row, valid = snapshot(pool, root, data, lengths, schedule, codec, net, arm, tick, path)
            models.setdefault(arm, {})[str(tick)] = row
            exact_boards[f"{arm}/{tick}"] = valid
    summary = json.loads((out/"summary.json").read_text())
    require(summary["models"] == models, "Incorrect per-model counts, guides or click breakdown")
    require(summary["paired"] == contrasts(exact_boards), "Incorrect paired prefix changes")
    print("Verified all fixed scripts, free click outcomes, intact prefixes and matched changes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "previous", "continued", "baseline", "vision"):
        parser.add_argument("--"+key, type=Path, required=True)
    verify(**vars(parser.parse_args()))
