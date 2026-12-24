"""Task 00436. Count familiar proposals, executed interventions and unassisted cursor games."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import cursor_check as cursor
from cursor_check import array, require
import cursorloop_scores as loops
from deepgrowth_scores import identical
from folio_eval import archive
from ratecontrol_check import manifest, verified
from selfplay_scores import all_moves, CODES, COMMANDS, decode
import square_check
import square_world

SOURCE = loops.SOURCE
LOOPS = "f8fdc14a0b08e7a8667c62b3516ca7804e788290e637be9eae6ba3c582acbb01"
ARMS = ("Slow", "Fade", "Stuck", "Rescue")
TICKS = (50000, 56000, 60000, 75000, 100000, 125000, 140000, 150000)
START, END = TICKS[0], TICKS[-1]


def first(flags):
    return START + 1 + int(flags.argmax()) if flags.any() else None


def activity(data, alpha):
    """Separate the presence of any known successor, a penalty on the winner, and a switch."""
    n = len(data["actions"])
    memory = array(data["familiarity"], (n, 5), np.float64, "successor familiarity")
    require(np.isfinite(memory).all() and memory.min() >= 0, "Invalid familiarity")
    squares = array(data["squares"], (n, 4, 5, 8, 8), np.float32, "raw commands")
    raw = array(data["proposed"], (n,), "S1", "proposal")
    actual = array(data["actions"], (n,), "S1", "executed commands")
    np.testing.assert_array_equal(raw, decode(squares), strict=True)
    scores = squares.mean((1, 3, 4), dtype=np.float64) - alpha*memory
    tied = (scores == scores.max(1, keepdims=True)).sum(1) > 1
    choice = np.where(tied, 5, scores.argmax(1))
    np.testing.assert_array_equal(actual, CODES[choice], strict=True)
    familiar = (memory > 0).any(1)
    known = ((raw[:, None] == CODES[None, :5]) & (memory > 0)).any(1)
    return dict(familiar=familiar, familiar_proposals=known, discounted=known & (alpha > 0),
                overrides=actual != raw)


def live_summary(data, prefix, held, lights, alpha, width):
    """Keep episode memory across intervals and count resolutions at the turn of the outcome."""
    n = len(data["actions"])
    require(0 < width <= n and n % width == 0, "Incomplete measurement interval")
    before, after = (array(data[k], (n, 2), np.uint8, k).astype(np.int16) for k in ("before", "after"))
    require((before < 36).all() and (after < 36).all(), "Invalid board")
    for k in ("reset", "repeated", "update"):
        array(data[k], (n,), bool, k)
    errors = array(data["errors"], (n, 3), np.float32, "recorded MSE")
    require(np.isfinite(errors).all() and errors.min() >= 0, "Invalid error")
    command = np.empty(n, np.float64)
    for lo in range(0, n, 1000):
        sl = slice(lo, lo+1000)
        command[sl] = loops.command_loss(data["squares"][sl], data["actions"][sl], lights[sl])
    flags = activity(data, alpha)
    flags.update(loops.events(data, prefix))
    teacher = cursor.teacher(*before.T)
    moved = (before != after).any(1)
    reserved = np.zeros((36, 36), bool)
    reserved[tuple(held[:, :2].T)] = True
    pre, post = reserved[tuple(before.T)], reserved[tuple(after.T)]
    require(not pre[data["reset"]].any() and not post[flags["hits"]].any(), "Reserved start or spawn")
    flags.update(updates=data["update"], moved=moved, stalled=~moved, novel=~flags["repeated"],
                 cursor_moved=before[:, 0] != after[:, 0], target_changed=before[:, 1] != after[:, 1],
                 correct_moves=data["actions"] == teacher, correct_proposals=data["proposed"] == teacher,
                 goals=flags["hits"] | flags["timeouts"], episodes=flags["both"] | flags["timeouts"],
                 held_before=pre, held_after=post)

    def row(lo, hi):
        def frequencies(key):
            return {c: int((data[key][lo:hi] == c.encode()).sum()) for c in COMMANDS}

        def mean(x):
            return float(x.mean(dtype=np.float64)) if x.size else None

        unique = np.unique(np.concatenate((before[lo:hi], after[lo:hi])), axis=0)
        latent, pixel, board = errors[lo:hi].T
        return dict(start=START+lo+1, end=START+hi, moves=hi-lo, commands=frequencies("actions"),
                    proposals=frequencies("proposed"), unique_boards=len(unique),
                    distinct_boards=int(reserved[tuple(unique.T)].sum()), board_mse=mean(board),
                    moving_mse=mean(board[moved[lo:hi]]), stalled_mse=mean(board[~moved[lo:hi]]),
                    pixel_mse=mean(pixel), latent_mse=mean(latent), command_mse=mean(command[lo:hi]),
                    **{k: int(v[lo:hi].sum()) for k, v in flags.items()})

    intervals = [row(i, i+width) for i in range(0, n, width)]
    totals = row(0, n)
    for key in flags:
        require(sum(r[key] for r in intervals) == totals[key], f"Nonadditive {key}")
    return dict(all=totals, last=intervals[-1], intervals=intervals, first_error=first(~flags["correct_moves"]),
                first_proposal_error=first(~flags["correct_proposals"]), first_timeout=first(flags["timeouts"]),
                first_held_before=first(pre), first_held_after=first(post),
                first_familiar=first(flags["familiar"]), first_familiar_proposal=first(flags["familiar_proposals"]),
                first_discounted=first(flags["discounted"]), first_override=first(flags["overrides"]),
                first_skipped=first(~data["update"]), distinct_boards=totals["distinct_boards"])


def retention(rows):
    return all(rows[str(t)]["held"]["hit"] >= 144 for t in TICKS[-3:])


def decision(arms, checks):
    def delta(test, base, duration):
        trial, control = (arms[a]["live"]["last"] for a in (test, base))
        require(trial["moves"] == control["moves"] == duration, "Wrong comparison interval")
        return trial["novel"] - control["novel"]

    extra = delta("Fade", "Slow", 10000)
    rescue = delta("Rescue", "Stuck", 1000)
    sustained = arms["Fade"]["sustained"]
    a, b = checks["Slow"], checks["Fade"]
    changed = first(a["actions"] != b["actions"])
    same_paths = all(a["digests"][k] == b["digests"][k] for k in loops.PATH)
    same_weights = a["weights"] == b["weights"]
    same_streams = a["digests"] == b["digests"]
    if changed is None:
        require(same_paths and same_weights and same_streams and arms["Slow"]["scores"] == arms["Fade"]["scores"],
                "Matching decisions failed to reproduce trajectories, weights or test scores")
    return dict(extra_novel=extra, novel_gain=extra >= 1000, sustained=sustained,
                success=extra >= 1000 and sustained, ceiling=arms["Slow"]["live"]["last"]["novel"] > 9000,
                first_divergence=changed, identical_trajectories=same_paths, identical_streams=same_streams,
                identical_weights=same_weights, rescue_extra_novel=rescue,
                rescue_first_divergence=first(checks["Stuck"]["actions"] != checks["Rescue"]["actions"]))


def run(out, parent, previous):
    files = manifest(parent, SOURCE)
    older = manifest(previous, LOOPS)

    def original(name):
        return verified(parent, files, "Lit/"+name)

    def prior(name):
        return verified(previous, older, name)

    reference = json.loads(prior("summary.json").read_text())
    require(reference["number"] == 420, "Wrong loop study")
    old = reference["arms"]
    with np.load(original("Live/stream.npz"), allow_pickle=False) as f:
        begin = np.flatnonzero(f["reset"][:START+1])[-1]
        prefix = {k: f[k][begin:START].copy() for k in loops.PATH}
    starts, _ = cursor.trials()
    cursor.check_layouts(starts)
    images, test_lights = square_check.render(), square_check.lights()
    lights = square_world.lights(END, 43402)[START:]
    checks, arms = {}, {}
    for arm in ARMS:
        folder = out/"arms"/arm
        long = arm in ("Slow", "Fade")
        alpha = .18 if arm in ("Fade", "Rescue") else 0.
        ticks = TICKS if long else (56000,)
        n = ticks[-1]-START
        info = json.loads((folder/"info.json").read_text())
        require(info["number"] == 421 and info["arm"] == arm and info["parent"] == SOURCE
                and info["loops"] == LOOPS and info["start"] == START and info["end"] == ticks[-1]
                and info["ticks"] == list(ticks) and info["alpha"] == alpha and info["half_life"] == 4
                and info["lr"] == (3.e-6 if long else 0.), f"Unexpected condition {arm}")
        with np.load(folder/"stream.npz", allow_pickle=False) as f:
            data = dict(f)
        require(len(data["actions"]) == n and (data["update"] == long).all(), "Wrong timeline")
        if arm in ("Slow", "Stuck"):
            with np.load(prior(f"arms/{arm}/stream.npz"), allow_pickle=False) as f:
                identical(dict(f), {k: v[:6000] for k, v in data.items() if k != "familiarity"})
            early = loops.live_summary({k: v[:6000] for k, v in data.items()}, prefix, starts[:180], lights[:6000])
            require(early == old[arm]["live"], f"Wrong vm-00420 {arm} live totals")
        live = live_summary(data, prefix, starts[:180], lights[:n], alpha, 10000 if long else 1000)
        require(live["all"]["updates"] == info["updates"], f"Wrong number of updates {arm}")
        digests = {k: hashlib.sha256(v).digest() for k, v in data.items()}
        weights = {t: hashlib.sha256(np.load(folder/"weights"/f"{t}.npy", allow_pickle=False)).digest()
                   for t in ticks}
        checks[arm] = dict(actions=data["actions"].copy(), digests=digests, weights=weights)
        del data
        rows = {}
        for t in ticks:
            with np.load(folder/"forecasts"/f"{t}.npz", allow_pickle=False) as f:
                trial = dict(f)
            row = square_check.recount(trial, starts, images, test_lights)
            held = row["held"]
            held["correct_moves"] = all_moves(trial["boards"], trial["actions"], held)
            if t == START or not long:
                source = START if long else 100000
                with np.load(original(f"Standard/forecasts/{source}.npz"), allow_pickle=False) as f:
                    identical(dict(f), trial)
            if arm in ("Slow", "Stuck") and t == 56000:
                with np.load(prior(f"arms/{arm}/forecasts/{t}.npz"), allow_pickle=False) as f:
                    identical(dict(f), trial)
                require(row == old[arm]["scores"][str(t)], "Wrong reference scores")
            rows[str(t)] = row
            print(arm, t, "verified first and both", held["hit"], held["second"], flush=True)
        arms[arm] = dict(scores=rows, live=live, sustained=retention(rows) if long else None)
    result = dict(number=421, arms=arms, escape=old["Escape"], decision=decision(arms, checks))
    archive(out/"summary.json", result, False)
    print("Verified", result["decision"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "loops"):
        parser.add_argument("--"+flag, required=True, type=Path)
    args = parser.parse_args()
    run(args.out, args.parent, args.loops)
