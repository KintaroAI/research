"""Task 485. Reconstruct mid-game histories and verify branch outcomes independently."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from cursor_check import array, require
from dreamcurve_verify import PREVIOUS, CONTINUED
import eight_verify as check
import mazecursor_verify as game
import paired_verify as prior
from pairedbase import initial
from ratecontrol_check import exact, manifest, verified


def directions(count):
    result = np.empty((4*count, 4), np.int8)
    result[:, 0] = np.arange(len(result)) % 4
    rng = np.random.default_rng(48501)
    result[:, 1:] = rng.integers(4, size=(len(result), 3), dtype=np.int8)
    return result


def check_roots(roots, data, live):
    """Replay both inputs per real decision. Check the recorded roots before issuing commands."""
    actions = live["actions"]
    n, steps = actions.shape
    valid = (actions >= 0) & (np.arange(steps) >= 1) & (np.arange(steps) <= steps-4)
    valid[:, 1:] &= live["after"][:, :-1, 0] != live["after"][:, :-1, 1]
    maze, step = np.nonzero(valid)
    for key, value in dict(maze=maze, step=step, starts=live["after"][maze, step-1],
                           live=actions[maze, step], lamp=data["lights"][maze, step],
                           actions=directions(len(maze))).items():
        exact(roots[key], value, key)
    history = array(roots["history"], (len(maze), 24, 64, 64), np.uint8, "root history")
    states = data["starts"].copy()
    film = np.empty((n, 24+2*steps, 64, 64), np.uint8)
    film[:, :24] = data["history"]
    digest = hashlib.sha256()
    hit = np.zeros(n, np.int16)
    for t in range(steps):
        ids = np.flatnonzero(hit == 0)
        exact(actions[:, t] >= 0, hit == 0, "active decisions")
        if not len(ids):
            break
        j = 2*t
        wanted = step == t
        exact(history[wanted], film[maze[wanted], j:j+24], "pre-command histories")
        a = prior.choose(live["live_policy"][ids, t])
        exact(actions[ids, t], a, "live action")
        result, success, _ = game.step(states[ids], a)
        exact(live["after"][ids, t], result, "observed board")
        for board in (states[ids], result):
            digest.update(np.ascontiguousarray(film[ids, j:j+24]))
            film[ids, j+24] = game.render(board, a, data["lights"][ids, t])
            j += 1
        states[ids] = result
        hit[ids[success]] = t+1
    exact(hit, live["hit"], "real clicks")
    require(digest.hexdigest() == live["history_sha256"].item(), "Different real trajectory")


def roots_from_archive(out, continued, files):
    roots = check.load(out/"roots.npz")
    path = verified(continued, files, "Student/eval/probes.npz")
    probes, _, _ = prior.probes(path.parent)
    snapshot = verified(continued, files, "Student/eval/1060000/predictions.npz")
    with np.load(snapshot, allow_pickle=False) as z:
        live = {k: z[k] for k in ("actions", "after", "live_policy", "hit", "history_sha256")}
    array(live["actions"], (288, 32), np.int8, "live decisions")
    check_roots(roots, probes, live)
    print("Verified every source trajectory and", len(roots["step"]), "pre-command histories", flush=True)
    return roots


def inputs(roots, pixels, chunk=256):
    """Hash step-major windows in small slices. Commands keep the last board's raw pixels."""
    actions = roots["actions"]
    size, steps = actions.shape
    digest = hashlib.sha256()
    samples = []
    selected = np.unique(np.array([0, len(roots["step"])//2, len(roots["step"])-1]))
    for t in range(steps):
        for offset in range(0, size, chunk):
            ids = np.arange(offset, min(offset+chunk, size))
            src = ids//4
            windows = np.empty((len(ids), 24, 64, 64), np.uint8)
            k = 23-2*t
            windows[:, :k] = roots["history"][src, 24-k:]
            for j in range(t+1):
                pair = windows[:, k+2*j:k+2*j+2]
                pair[:, :, :16] = 22
                for a in range(5):
                    x = 8+10*a
                    mask = actions[ids, j] == a
                    pair[:, :, 4:12, x:x+8] = 48
                    pair[mask, :, 4:12, x:x+8] = roots["lamp"][src[mask], None]
                pair[:, 0, 16:] = windows[:, k+2*j-1, 16:]
                if j < t:
                    pair[:, 1, 16:] = pixels[ids, j, 16:]
            digest.update(windows)
            mask = np.isin(src, selected)
            if mask.any():
                samples.append((windows[mask], pixels[ids[mask], t:t+1]))
    return digest.hexdigest(), samples


def forecasts(out, label, roots, path, codec, net):
    weights = array(np.load(path, allow_pickle=False), (check.WIDTH,), np.float32, "teacher")
    rows = check.load(out/(label+".npz"))
    require(np.isfinite(weights).all() and rows["weights_sha256"].item() == check.digest(weights),
            "Wrong frozen teacher")
    pixels = array(rows["results"], (*roots["actions"].shape, 64, 64), np.uint8, "dreams")
    digest, samples = inputs(roots, pixels)
    require(rows["history_sha256"].item() == digest, "Different imagined inputs")
    xs, ys = (np.concatenate(parts) for parts in zip(*samples, strict=True))
    error = 0
    for start in range(0, len(xs), 16):
        batch = slice(start, start+16)
        pred, _ = check.predict(codec, net, weights, xs[batch])
        error = max(error, check.close_pixels(pred[:, :1], ys[batch], label))
    print(label, "matched all histories and", len(xs), "CPU forecasts, largest difference", error, flush=True)
    return np.concatenate([prior.read(pixels[i:i+512]) for i in range(0, len(pixels), 512)])


def simulate(roots):
    """Use the actual pre-decision maze for the full physical trajectory."""
    shape = roots["actions"].shape
    initial = np.repeat(roots["starts"], 4, axis=0)
    actual = np.repeat(initial[:, None], shape[1], axis=1)
    cell, _, masks = initial.T
    wall, edge = np.zeros(shape, bool), np.zeros(shape, bool)
    delta = np.array([-6, 6, -1, 1])
    for i, action in enumerate(roots["actions"].T):
        require(((action >= 0) & (action < 4)).all(), "Expected directions only")
        target = cell+delta[action]
        edge[:, i] = ((target < 0) | (target >= 36)
                      | ((action >= 2) & (cell//6 != target//6)))
        dest = np.where(edge[:, i], cell, target)
        wall[:, i] = ((masks >> dest) & 1) != 0
        cell = actual[:, i, 0] = np.where(wall[:, i], cell, dest)
    return actual, dict(wall=wall, legal=~(wall | edge), edge=edge)


def attempts(keep, right, masks):
    """Apply the full prefix's filter to local correctness, including earlier contacts."""
    result = {}
    for kind, mask in masks.items():
        i, j = np.nonzero(mask)
        retained = keep[i]
        exact_step = right[i, j]
        result[kind] = dict(n=len(i), exact=int(exact_step.sum()), kept=int(retained.sum()),
                            correct=int(exact_step[retained].sum()), lost=int(exact_step[~retained].sum()),
                            filtered_wrong=int((~exact_step[~retained]).sum()),
                            wrong_kept=int((~exact_step[retained]).sum()))
    return result


def arrivals(truth, dream, keep):
    """Evaluate the first apparent arrival, even if an earlier or later board was unreadable."""
    real = truth[:, :, 0] == truth[:, :, 1]
    claims = (dream[:, :, 0] == dream[:, :, 1]) & (dream[:, :, 0] >= 0)
    first = claims & (claims.cumsum(1) == 1)
    reached = real.any(1)
    predicted = first.any(1)
    correct = (first & real).any(1)
    same = (first & real & (real.cumsum(1) == 1)).any(1)
    totals = {}
    for kind, use in (("all", np.ones_like(keep)), ("kept", keep), ("rejected", ~keep)):
        totals[kind] = dict(n=int(use.sum()), actual=int(reached[use].sum()), claimed=int(predicted[use].sum()),
                            true=int(correct[use].sum()), false=int((predicted & ~correct)[use].sum()),
                            missed=int((reached & ~correct)[use].sum()), exact_time=int(same[use].sum()))
    return totals


def prefix(right, readable, h):
    valid = readable[:, :h].all(1)
    intact = right[:, :h].all(1)
    return dict(exact=intact, kept=valid, correct=valid & intact, wrong_kept=valid & ~intact)


def evaluate_group(truth, contact, dream):
    right = (dream == truth).all(-1)
    readable = np.minimum(dream[..., 0], dream[..., 1]) >= 0
    n = len(right)
    horizon, matched = {}, {}
    for h in range(1, 5):
        flags = matched[str(h)] = prefix(right, readable, h)
        keep = flags["kept"]
        row = dict(n=n, rejected=int((~keep).sum()))
        row.update({k: int(a.sum()) for k, a in flags.items()})
        for name, stop in (("first", 1), ("all", h)):
            row[name] = attempts(keep, right, {k: a[:, :stop] for k, a in contact.items()})
        horizon[str(h)] = row
    counts = arrivals(truth, dream, keep)
    kept, correct = row["kept"], row["correct"]
    claim = counts["kept"]
    screen = (kept > 0 and 2*kept >= n and 20*correct >= 19*kept
              and claim["claimed"] > 0 and 20*claim["true"] >= 19*claim["claimed"])
    return dict(horizon=horizon, arrivals=counts, screen=screen), matched


def changes(a, b):
    return dict(both=int((a & b).sum()), gained=int((~a & b).sum()),
                lost=int((a & ~b).sum()), neither=int((~a & ~b).sum()))


def score(roots, predictions):
    actual, contact = simulate(roots)
    same = roots["actions"][:, 0] == np.repeat(roots["live"], 4)
    models = {label: {} for label in predictions}
    paired = {}
    for group, use in (("same", same), ("alternative", ~same), ("all", np.ones_like(same))):
        subset = {k: x[use] for k, x in contact.items()}
        histories = {}
        for name, boards in predictions.items():
            models[name][group], histories[name] = evaluate_group(actual[use], subset, boards[use])
        paired[group] = {h: {k: changes(a, histories["60k"][h][k]) for k, a in flags.items()}
                         for h, flags in histories["12k"].items()}
    return dict(histories=len(roots["step"]), mazes=len(np.unique(roots["maze"])), models=models, paired=paired)


@torch.inference_mode()
def verify(out, vision, previous, continued):
    cfg = json.loads((out/"config.json").read_text())
    expected = dict(previous=PREVIOUS, continued=CONTINUED, ages=[12000, 60000], seed=48501, steps=4)
    require(all(cfg[k] == v for k, v in expected.items()), "Unexpected branch configuration")
    files = manifest(continued, CONTINUED)
    roots = roots_from_archive(out, continued, files)
    codec, net = initial(vision, "cpu")
    require(all(not m.training and not any(p.requires_grad for p in m.parameters()) for m in (codec, net)),
            "Expected frozen networks")
    paths = {"12k": verified(previous, manifest(previous, PREVIOUS), "Teacher/demo/weights/1012000.npy"),
             "60k": verified(continued, files, "Teacher/demo/weights/1060000.npy")}
    dreams = {k: forecasts(out, k, roots, path, codec, net) for k, path in paths.items()}
    found = score(roots, dreams)
    reported = json.loads((out/"summary.json").read_text())
    for key, value in found.items():
        require(reported[key] == value, "Incorrect branch scores for "+key)
    print("Verified prefix, readability, arrival, contact and paired scores in every group")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "vision", "previous", "continued"):
        parser.add_argument("--"+key, type=Path, required=True)
    verify(**vars(parser.parse_args()))
