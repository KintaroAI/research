"""Tasks 482–483. Verify alternate histories, simulator answers and live isolation."""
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
import paired_verify as test
from priming_audit import require
import randommoves_verify as random_play
from ratecontrol_check import exact, manifest, verified


RANDOM = "2b87c22961687de84617c4dd9ffb2b278444374631a1b93189682144117a237f"
QUERY = "e5587dc13c9675c1da5950fb91c3530f26ca1982c6ebd381df8293b35f7cf5b6"
DOUBLE = "256283cc999e596e084272991362ea1e7ba43671fb7751036f19033375e759ab"


def doubled(original):
    """Replay extra draws by rank among unused timestamps, in chronological order."""
    exact(original, random_play.schedule(), "Original query schedule")
    result = original.copy()
    rng = np.random.default_rng(48301)
    for start in range(prior.BEGIN, prior.END, 12000):
        available = np.flatnonzero(original[start:start+12000] == -1)
        ranks = rng.choice(len(available), size=600, replace=False)
        ticks = start+available[np.sort(ranks)]
        result[ticks] = rng.integers(4, size=600, dtype=np.int8)
    require(check.digest(result) == DOUBLE, "Unexpected doubled schedule")
    return result


def shared_prefix(data, query_run, files, original, direction):
    """The first additional query affects learning only after its live decision."""
    first = int(np.flatnonzero((original < 0) & (direction >= 0))[0])
    with np.load(verified(query_run, files, "Student.npz"), allow_pickle=False) as old:
        for k in ("before", "policy", "actions", "outcome", "actual", "after"):
            exact(data[k][:first+1], old[k][:first+1], "Live prefix with vm467 "+k)
    print("Matched vm467 through decision", first+1, "before the extra loss", flush=True)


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
    exact(saved["direction"], direction, "Query directions")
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


def coverage(data, saved, original):
    """Separate the original and extra events on this run's own trajectory."""
    i = saved["ticks"]-1
    a = saved["direction"][i]
    old = original[i] >= 0
    same = data["actions"][i] == a
    start = saved["before"]
    after, _, wall = world.step(start, a)
    moved = start[:, 0] != after[:, 0]
    correct = (test.read(saved["forecast"]) == after).all(1)
    click = data["hit"][i]
    flags = dict(wall=wall, edge=~wall & ~moved, moved=moved, duplicate=same,
                 duplicate_wall=same & wall, correct=correct, moved_correct=moved & correct,
                 wall_correct=wall & correct, live_click=click, live_reset=click | data["timeout"][i])

    def counts(select):
        return dict(n=int(select.sum()), **{k: int(v[select].sum()) for k, v in flags.items()})

    return dict(total=counts(i >= prior.BEGIN), alternatives=counts(~same),
                periods=[counts((i >= t-12000) & (i < t)) for t in prior.NEW],
                original=counts(old), extra=counts(~old))


@torch.inference_mode()
def verify(out, previous, reference, random_run, control, parent, first, vision, query_run=None):
    files = manifest(previous, prior.PREVIOUS)
    ref = manifest(reference, random_play.REFERENCE)
    rand = manifest(random_run, RANDOM)
    resume = prior.restore(previous, files, reference)
    cfg = json.loads(verified(reference, ref, "config.json").read_text())
    cfg.update(reference=random_play.REFERENCE, random_run=RANDOM, query_count=2400, query_weight=4/22)
    original = check.load(verified(random_run, rand, "injections.npz"))["forced"]
    exact(original, random_play.schedule(), "Archived intervention schedule")
    direction = original
    comparisons = [(reference, ref), (random_run, rand)]
    if query_run is not None:
        archived = manifest(query_run, QUERY)
        comparisons.append((query_run, archived))
        require(cfg == json.loads(verified(query_run, archived, "config.json").read_text()),
                "Changed vm467 setup")
        with np.load(verified(query_run, archived, "queries.npz"), allow_pickle=False) as old:
            exact(old["direction"], original, "Original vm467 query directions")
            exact(old["ticks"], np.flatnonzero(original >= 0)+1, "Original vm467 query ticks")
        direction = doubled(original)
        cfg.update(query_run=QUERY, extra_seed=48301, query_count=4800)
    require(json.loads((out/"config.json").read_text()) == cfg, "Unexpected query configuration")
    plan = check.load(out/"mazes.npz")
    for root, archive in comparisons:
        standard = check.load(verified(root, archive, "mazes.npz"))
        for key in ("starts", "lights"):
            exact(plan[key], standard[key], "Comparison schedule "+key)
    d, spans = prior.schedule(plan, control, live.excluded(first, parent))
    data = check.load(out/"Student.npz")
    require(data["actions"].shape == (prior.END,), "Wrong stream length")
    prior.prefix(data, check.load(verified(previous, files, "Student.npz")))
    if query_run is not None:
        shared_prefix(data, query_run, archived, original, direction)
    # Reconstruct the greedy life without access to the alternate actions or outcomes.
    film, wall = play.reconstruct(plan, data)
    saved = check.load(out/"queries.npz")
    n, same, blocked = queries(plan, data, film, saved, direction)
    print("Verified", n, "queries,", same, "duplicates and", blocked, "internal walls", flush=True)
    work = prior.training(out, data, film)
    prior.forecasts(out, vision, resume, data, film, work)
    del film, work
    report = json.loads((out/"summary.json").read_text())
    counts = coverage(data, saved, original)
    if query_run is None:
        counts.pop("original")
        counts.pop("extra")
    else:
        print("Verified separate query totals", counts["original"], counts["extra"], flush=True)
    require(counts == report["queries"], "Incorrect query counts")
    del saved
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
    parser.add_argument("--query-run", type=Path, help="Verified vm467 archive for doubled queries")
    verify(**vars(parser.parse_args()))
