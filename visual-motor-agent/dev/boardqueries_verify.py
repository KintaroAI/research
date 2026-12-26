"""Task 482. Verify alternate histories, one-step simulator answers and live isolation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import eight_verify as check
import livemaze as live
import livemaze_verify as play
import longmentor_verify as prior
import mazecursor_verify as world
import mazementor_verify as mentor
from priming_audit import require
import randommoves_verify as random_play
from ratecontrol_check import exact, manifest, verified


RANDOM = "2b87c22961687de84617c4dd9ffb2b278444374631a1b93189682144117a237f"


def bounds(forecast, target):
    """Extreme possible board MSEs before rounding to the archived gray levels."""
    values = forecast[:, 16:].astype(np.float64)
    truth = target[:, 16:].astype(np.float64)
    low = np.maximum(values-.5, 0)
    high = np.minimum(values+.5, 255)
    nearest = np.maximum(np.maximum(low-truth, truth-high), 0)
    farthest = np.maximum(high-truth, truth-low)
    return tuple((delta**2).mean((1, 2))/255**2 for delta in (nearest, farthest))


def check_mse(forecast, target, mse):
    require(forecast.shape == target.shape and forecast.dtype == np.uint8, "Query images")
    require(mse.shape == (len(target),) and mse.dtype == np.float32 and np.isfinite(mse).all()
            and (mse >= 0).all(), "Invalid query losses")
    for start in range(0, len(mse), 128):
        batch = slice(start, start+128)
        low, high = bounds(forecast[batch], target[batch])
        # GPU computation uses float32 normalization and reductions.
        tol = 1e-10+8e-6*high
        require(((mse[batch] >= low-tol) & (mse[batch] <= high+tol)).all(),
                "Query loss incompatible with rounded board")


def history_digests(film, indexes, commands):
    """Use the last 23 real images followed by the supplied command, excluding its answer."""
    hashes = []
    for i, command in zip(indexes, commands, strict=True):
        h = hashlib.sha256(film[2*i+1:2*i+24])
        h.update(command)
        hashes.append(h.hexdigest())
    return np.asarray(hashes, dtype="S64")


def queries(plan, data, film, saved, direction):
    exact(saved["direction"], direction, "vm466 directions")
    i = np.flatnonzero(direction >= 0)
    exact(saved["ticks"], i+1, "Query ticks")
    a = direction[i]
    start = data["before"][i]
    after, hit, wall = world.step(start, a)
    require(not hit.any(), "A direction cannot click")
    exact(saved["before"], start, "Query origin")
    exact(saved["after"], after, "Query result before replacement")
    lights = plan["lights"][data["game"][i], data["step"][i]]
    commands = world.render(start, a, lights)
    targets = world.render(after, a, lights)
    exact(saved["command"], commands, "Alternate command and lamp")
    exact(saved["target"], targets, "Simulated target")
    exact(saved["input_sha256"], history_digests(film, i, commands), "Alternate input")
    same = a == data["actions"][i]
    # The light alone distinguishes two different actions, even on stationary boards.
    exact((film[2*i+24] == commands).all((1, 2)), same, "Alternate command in real stream")
    exact((film[2*i+25] == targets).all((1, 2)), same & ~data["timeout"][i],
          "Alternate result in real stream")
    check_mse(saved["forecast"], targets, saved["mse"])
    if same.any():
        delta = np.abs(saved["forecast"][same].astype(np.int16)-data["outcome"][i[same]])
        require(delta.max() <= 1 and delta.mean() < .001, "Different duplicate forecast")
        print("Duplicate query forecast pixels differing by one level", int(np.count_nonzero(delta)),
              "of", delta.size, flush=True)
    return len(i), int(same.sum()), int(wall.sum())


@torch.inference_mode()
def verify(out, previous, reference, random_run, control, parent, first, vision):
    files = manifest(previous, prior.PREVIOUS)
    ref = manifest(reference, random_play.REFERENCE)
    rand = manifest(random_run, RANDOM)
    resume = prior.restore(previous, files, reference)
    cfg = json.loads(verified(reference, ref, "config.json").read_text())
    cfg.update(reference=random_play.REFERENCE, random_run=RANDOM, query_count=2400, query_weight=4/22)
    require(json.loads((out/"config.json").read_text()) == cfg, "Unexpected query configuration")
    plan = check.load(out/"mazes.npz")
    for root, archive in ((reference, ref), (random_run, rand)):
        standard = check.load(verified(root, archive, "mazes.npz"))
        for key in ("starts", "lights"):
            exact(plan[key], standard[key], "Comparison schedule "+key)
    d, spans = prior.schedule(plan, control, live.excluded(first, parent))
    direction = check.load(verified(random_run, rand, "injections.npz"))["forced"]
    exact(direction, random_play.schedule(), "Archived intervention schedule")
    data = check.load(out/"Student.npz")
    require(data["actions"].shape == (prior.END,), "Wrong stream length")
    prior.prefix(data, check.load(verified(previous, files, "Student.npz")))
    # Reconstruct the greedy life without access to the alternate actions or outcomes.
    film, wall = play.reconstruct(plan, data)
    n, same, blocked = queries(plan, data, film, check.load(out/"queries.npz"), direction)
    print("Verified", n, "queries,", same, "duplicates and", blocked, "internal walls", flush=True)
    work = prior.training(out, data, film)
    prior.forecasts(out, vision, resume, data, film, work)
    del film, work
    report = json.loads((out/"summary.json").read_text())
    stats = prior.live_scores(data, wall, d, spans)
    require(stats == report["played"], "Incorrect live counts")
    require(random_play.periods(stats["blocks"]) == report["periods"], "Incorrect 12k totals")
    require(mentor.streak(data) == report["streak"], "Incorrect closing run")
    del data
    print("Verified real histories, masks, simulator outcomes, blocks and closing streak", flush=True)
    prior.fixed(out, previous, files, parent, vision, report["held"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "previous", "reference", "random-run", "control", "parent", "first", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    verify(**vars(parser.parse_args()))
