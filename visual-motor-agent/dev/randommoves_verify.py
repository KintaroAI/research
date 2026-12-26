"""Task 481. Check the imposed directions, simulator, paired supervision and open tests."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import eight_verify as check
import livemaze as live
import livemaze_verify as play
import longmentor_verify as prior
import mazementor_verify as mentor
from paired_check import readout
from priming_audit import require
from ratecontrol_check import exact, manifest, verified


REFERENCE = "1a884c68d3f646359f0da0ae7e9a19357149a4d0bdb0e319fdd580e76a4c5054"
FORCED = "f4bb217c16b87adc421490522716384c4eabdbc0cd96c849e506dd4719b857ae"
BEGIN, END = prior.BEGIN, prior.END


def schedule():
    """Replay the preselected positions and direction draws, including agreements."""
    rng = np.random.default_rng(48101)
    forced = np.full(END, -1, np.int8)
    for offset in range(BEGIN, END, 12000):
        steps = np.sort(rng.choice(12000, 600, replace=False))
        forced[offset+steps] = rng.integers(4, size=600, dtype=np.int8)
    require(check.digest(forced) == FORCED, "Random schedule changed")
    return forced


def choices(data, proposed, forced):
    winners = check.read(data["policy"]).argmax(1).astype(np.int8)
    exact(proposed, winners, "Original proposal")
    executed = winners.copy()
    mask = forced >= 0
    executed[mask] = forced[mask]
    exact(data["actions"], executed, "Imposed or greedy actions")


def exposure(forced, reset, labels, begin=BEGIN):
    """Map each target back to its event, including overlapping windows at resumption."""
    indexes = 2*(np.arange(begin, len(forced))-4)
    frames = indexes[:, None, None]+np.arange(2)[None, :, None]+np.arange(8)
    counts = np.bincount(frames[labels], minlength=2*len(forced)).reshape(-1, 2)
    selected = forced >= 0
    require(not counts[selected, 0].any(), "Imitated a supplied command")
    require(not counts[reset, 1].any(), "Learned a replacement board")
    # A forced result can occur only as the first frame following that same given
    # command. Earlier queries stop at the command, and later ones already saw it.
    i = np.flatnonzero(selected)
    eligible = ~reset[i] & (i+4 >= begin) & (i+4 < len(forced))
    exact(counts[i, 1], eligible.astype(counts.dtype), "Supplied result exposure")
    return counts


def labels(forced, reset, begin=BEGIN):
    return readout(forced >= 0, reset)[begin-16:]


def check_losses(valid, losses):
    empty = ~valid.any((1, 2))
    no_code = ~valid.reshape(len(valid), 2, 2, 4).all(-1).any((1, 2))
    require(not losses[empty].any(), "Grounded loss without a target")
    require(not losses[no_code, 0].any(), "Partial group in code loss")
    return int(empty.sum())


def training(out, data, film, forced):
    work = check.load(out/"learning.npz")
    reset = data["hit"] | data["timeout"]
    valid = work["valid"]
    exact(valid, labels(forced, reset), "Injected or replacement target")
    counts = exposure(forced, reset, valid)
    exact(work["ticks"], np.array(prior.AUDIT), "Training audit times")
    for tick, images in zip(work["ticks"], work["windows"], strict=True):
        exact(images, prior.clip(film, tick), "Training window at "+str(tick))
    for key in ("losses", "disagreement"):
        x = work[key]
        require(x.shape == (END-BEGIN, 2) and x.dtype == np.float32 and np.isfinite(x).all()
                and (x >= 0).all(), "Invalid "+key)
    empty = check_losses(valid, work["losses"])
    for arm, state, saved in zip(mentor.ARMS, mentor.optimizer(out, END), mentor.weights(out, END), strict=True):
        exact(state, saved, "Final "+arm)
    print("Verified", len(valid), "updates,", empty, "agreement only,",
          int(counts[forced >= 0, 1].sum()), "grounded injected results", flush=True)
    return work


def periods(blocks):
    """Keep cross-boundary stalls and maze completions in the block where they occurred."""
    result = []
    for start in range(0, len(blocks), 12):
        group = blocks[start:start+12]
        row = dict(start=group[0]["start"], stop=group[-1]["stop"],
                   commands=[sum(column) for column in zip(*(b["commands"] for b in group), strict=True)])
        for k in group[0].keys()-row.keys():
            row[k] = sum(b[k] for b in group)
        result.append(row)
    return result


@torch.inference_mode()
def verify(out, previous, reference, control, parent, first, vision):
    files = manifest(previous, prior.PREVIOUS)
    ref = manifest(reference, REFERENCE)
    resume = prior.restore(previous, files, reference)
    cfg = json.loads(verified(reference, ref, "config.json").read_text())
    cfg.update(reference=REFERENCE, random_seed=48101, random_per_block=600)
    require(json.loads((out/"config.json").read_text()) == cfg, "Unexpected random-move configuration")
    plan = check.load(out/"mazes.npz")
    reference_plan = check.load(verified(reference, ref, "mazes.npz"))
    for key in ("starts", "lights"):
        exact(plan[key], reference_plan[key], "vm465 "+key)
    distances, spans = prior.schedule(plan, control, live.excluded(first, parent))
    injections = check.load(out/"injections.npz")
    forced = injections["forced"]
    exact(forced, schedule(), "Supplied commands")
    data = check.load(out/"Student.npz")
    require(data["actions"].shape == (END,), "Wrong stream length")
    prior.prefix(data, check.load(verified(previous, files, "Student.npz")))
    choices(data, injections["proposed"], forced)
    film, wall = play.reconstruct(plan, data, forced)
    print("Matched all commands, histories, simulator outcomes and vm464 prefix", flush=True)
    work = training(out, data, film, forced)
    # Each of the six fixed CPU samples has at least its first command unmasked
    # for this schedule, even when the corresponding board is a replacement.
    prior.forecasts(out, vision, resume, data, film, work)
    del film, work
    summary = json.loads((out/"summary.json").read_text())
    stats = prior.live_scores(data, wall, distances, spans)
    require(stats == summary["played"], "Live score mismatch")
    require(periods(stats["blocks"]) == summary["periods"], "Incorrect 12k totals")
    print("Matched all live blocks and 12k totals", flush=True)
    del data
    prior.fixed(out, previous, files, parent, vision, summary["held"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "previous", "reference", "control", "parent", "first", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    verify(**vars(parser.parse_args()))
