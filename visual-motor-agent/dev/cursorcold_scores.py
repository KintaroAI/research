"""Task 00446. Compare acquisition from a common draw with retention after each student's switch."""
import argparse
from itertools import permutations
import json
from pathlib import Path

import numpy as np

from cursor_check import array, check_layouts, require, trials
import cursorblock_check as block
from cursorblock_scores import diagnostic, live
from cursorblock_world import END, TICKS
from cursorboost_arrival import arrivals
from cursorboost_scores import LATE, PRACTICE, matched, outcomes
from cursormean_scores import constant_teacher
from cursormean_train import MEAN
from cursorpractice_scores import breakdown, responses
from cursorteach_eval import totals
from cursorteach_scores import disagreement, distances, exposure, openings
from cursortrace_scores import compare
from cursortrace_stability import overlap
from deepgrowth_scores import identical
from folio_eval import archive
from ratecontrol_check import manifest, verified
from selfplay_scores import all_moves
import square_check

ARMS = ("Control", "Mean", "Ramp", "Reward")
PAIRS = tuple(permutations(ARMS, 2))
READOUT = (0, *TICKS[-3:])


def demo_hits(practice):
    files = manifest(practice, PRACTICE)
    with np.load(verified(practice, files, "practice/demos.npz"), allow_pickle=False) as data:
        cursor, goal, after, _ = array(data["teach"], (END, 4), np.uint8, "practice").T
    hits = cursor == goal
    require(np.array_equal(hits, goal != after) and not hits[-3:].any(),
            "Wrong demonstration click or discount across the switch")
    return hits


def schedule(name, demos, stream, hits, wrong):
    """Only Reward has click discounts. Ramp reaches the constant weight on update 20,000."""
    require(name in ARMS and "rates" not in stream, "Unexpected training schedule")
    teacher = name != "Control"
    for key in ("penalty", "teacher_loss"):
        require((key in stream) == teacher, f"Unexpected {key} record")
    n = len(hits)
    errors = array(stream["errors"], (n, 3), np.float32, "student errors")
    require(np.isfinite(errors).all() and (errors >= 0.).all(), "Invalid errors")
    if not teacher:
        return exposure(name, hits, wrong, None), None
    penalty = array(stream["penalty"], (n,), np.float32, "penalty")
    loss = stream["teacher_loss"]
    if name == "Reward":
        return exposure(name, hits, wrong, penalty), disagreement(loss, penalty, errors)
    if name == "Mean" or not demos:
        return constant_teacher(loss, penalty, errors)
    ramp = np.minimum(np.arange(n), 19999)*MEAN/19999
    np.testing.assert_array_equal(penalty, ramp.astype(np.float32), strict=True)
    counts = exposure("Control", hits, wrong, None)
    counts["mean_penalty"] = float(ramp.mean())
    data = disagreement(loss, penalty, errors)
    for row in [data["all"], *data["intervals"]]:
        row["reduced"] = 0
    return counts, data


def drift(folder, initial, previous):
    """Normalize both phases to the original random draw. Check both sides of each switch."""
    result = {}
    for t in TICKS:
        vectors = []
        for kind in ("weights", "teacher"):
            current = np.load(folder/kind/f"{t}.npy", allow_pickle=False)
            if t == 0:
                expected = initial if previous is None else np.load(
                    previous/kind/f"{END}.npy", allow_pickle=False)
                np.testing.assert_array_equal(current, expected, strict=True)
            vectors.append(current)
        result[str(t)] = distances(initial, *vectors)
    return result


def recount(out, name, initial, hits=None):
    demos = hits is not None
    folder = out/("demos" if demos else "arms")/name
    previous = None if demos else out/"demos"/name
    prefix = "demo_" if demos else ""
    result = {}
    with np.load(folder/"stream.npz", allow_pickle=False) as stream:
        if demos:
            wrong = np.zeros_like(hits)
        else:
            play = result["live"] = live(folder)
            play["responses"] = responses(folder, play)
            c, g, _ = stream["before"].T
            click = stream["actions"] == b"C"
            hits, wrong = click & (c == g), click & (c != g)
            require(hits.sum() == play["all"]["hits"] and wrong.sum() == play["all"]["wrong_click"],
                    "Different click counts")
        result[prefix+"exposure"], teacher = schedule(name, demos, stream, hits, wrong)
    if teacher is not None:
        teacher["weights"] = drift(folder, initial, previous)
        result[prefix+"teacher"] = teacher
    else:
        start = np.load(folder/"weights/0.npy", allow_pickle=False)
        expected = initial if demos else np.load(previous/f"weights/{END}.npy", allow_pickle=False)
        np.testing.assert_array_equal(start, expected, strict=True)
    return result


def tests(folder, tick, fixtures, reference=None):
    """Rebuild commands and game trajectories from forecast squares for students and teachers."""
    def read(prefix):
        with np.load(folder/f"{prefix}{tick}.npz", allow_pickle=False) as source:
            data = dict(source)
        if reference is not None:
            path, age = reference
            with np.load(path/f"{prefix}{age}.npz", allow_pickle=False) as old:
                identical(dict(old), data)
        return data

    starts, images, lighting, noise = fixtures
    empty, obstacles = read(""), read("block_")
    row = square_check.recount(empty, starts, images, lighting)
    row["held"]["correct_moves"] = all_moves(empty["boards"], empty["actions"], row["held"])
    row.update(block.recount_blocks(obstacles, images, noise))
    return row, empty, obstacles


def checkpoint(folder, tick, fixtures, reference):
    row, empty, obstacles = tests(folder/"forecasts", tick, fixtures, reference)
    row["diagnostic"] = diagnostic(folder, tick)
    row["routes"] = breakdown(folder, tick, row)
    games = outcomes(row, empty, obstacles)
    games["first"] = empty["hit"][:180, 0] > 0
    games["pairs"] = (obstacles["hit"][:72].reshape(36, 2) == 3).all(axis=1)
    require(games["first"].sum() == row["held"]["hit"] and
            games["pairs"].sum() == row["paired"]["three"], "Wrong matched game counts")
    nav = arrivals(obstacles["boards"], obstacles["actions"])
    require(nav["immediate"]+nav["delayed"] == row["block"]["hit"]
            and nav["wrong"] == row["wrong_click"], "Wrong obstacle clicks")
    return row, games, nav


def acquisition(scores):
    def crossing(key):
        return next((t for t in TICKS if scores[str(t)]["held"][key] >= 144), None)
    return dict(first_144=crossing("second"), first_144_single=crossing("hit"))


def phase(out, arms, fixtures, demos):
    phase_name, key = ("demos", "practice") if demos else ("arms", "scores")
    wins, navigation, choices = {}, {}, {}
    changes = {f"{a}_vs_{b}": {} for a, b in PAIRS}
    for name in arms:
        arms[name][key] = {}
    for tick in TICKS:
        t = str(tick)
        wins[t], navigation[t], choices[t] = {}, {}, {}
        for name in arms:
            folder = out/phase_name/name
            ref = None
            if not tick:
                if not demos:
                    ref = (out/"demos"/name/"forecasts", END)
                elif name != "Control":
                    ref = (out/"demos/Control/forecasts", 0)
            row, wins[t][name], navigation[t][name] = checkpoint(folder, tick, fixtures, ref)
            arms[name][key][t] = row
            choices[t][name] = openings(folder, tick)
            print(key, name, t, "first", row["held"]["hit"], "both", row["held"]["second"],
                  "obstacles", row["block"]["hit"], "detours", row["axial"]["hit"],
                  "pairs", row["paired"]["three"], flush=True)
        for a, b in PAIRS:
            changes[f"{a}_vs_{b}"][t] = {
                k: matched(flags, wins[t][a][k]) for k, flags in wins[t][b].items()}
    return wins, changes, navigation, choices


def retention(checks):
    """Identify each student's original wins and new wins on the same ordered layouts."""
    initial = checks["0"]

    def counts(current):
        item = matched(initial, current)
        return dict(retained=item["both"], acquired=item["gained"], lost=item["lost"],
                    acquired_ids=item["gained_ids"], lost_ids=item["lost_ids"])

    late = np.stack([checks[str(t)] for t in READOUT[1:]])
    return dict(initial=int(initial.sum()), checks={t: counts(x) for t, x in checks.items()},
                all_three=counts(late.all(axis=0)), any_check=counts(late.any(axis=0)))


def decisions(arms):
    # The common baseline for comparing complete treatments is the random draw.
    # Each different start of play remains the reference for that student's retention.
    data = {name: dict(live=arm["live"], scores={"0": arm["practice"]["0"],
                     **{t: arm["scores"][t] for t in LATE}}) for name, arm in arms.items()}
    return {f"{a}_vs_{b}": compare(data, a, b) for a, b in PAIRS}


def read_teachers(out, arms, fixtures):
    results = json.loads((out/"teachers.json").read_text())
    require(set(results) == set(ARMS[1:]), "Unexpected teacher arms")
    for name, scores in results.items():
        require(set(scores) == set(map(str, READOUT)), "Unexpected teacher ages")
        for tick in READOUT:
            _, empty, blocked = tests(out/"teachers"/name, tick, fixtures)
            require(totals(empty, blocked) == scores[str(tick)], "Teacher score mismatch")
        arms[name]["readout"] = scores


def run(out, practice, demos_only=False):
    hits = demo_hits(practice)
    initial = np.load(out/"demos/Control/weights/0.npy", allow_pickle=False)
    starts, _ = trials()
    check_layouts(starts)
    fixtures = starts, square_check.render(), square_check.lights(), block.lights()
    arms = {name: recount(out, name, initial, hits) for name in ARMS}
    _, changes, navigation, choices = phase(out, arms, fixtures, True)
    for arm in arms.values():
        arm["acquisition"] = acquisition(arm["practice"])
    archive(out/"demos.json", dict(number=431, arms=arms, matched=changes,
                                   arrivals=navigation, openings=choices), False)
    if demos_only:
        return

    for name in arms:
        arms[name].update(recount(out, name, initial))
    wins, changes, navigation, choices = phase(out, arms, fixtures, False)
    read_teachers(out, arms, fixtures)
    retained, stability = {}, {}
    for name in arms:
        retained[name] = {k: retention({t: row[name][k] for t, row in wins.items()})
                          for k in wins["0"][name]}
        stability[name] = overlap(np.stack([row[name]["axial"] for row in wins.values()]))
    archive(out/"retention.json", dict(ticks=list(TICKS), late=list(READOUT[1:]), arms=retained), False)
    archive(out/"stability.json", dict(ticks=list(TICKS), arms=stability), False)
    archive(out/"arrivals.json", navigation, False)
    archive(out/"openings.json", choices, False)
    archive(out/"summary.json", dict(number=431, arms=arms, matched=changes, decision=decisions(arms)), False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "practice"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--demos-only", action="store_true")
    run(**vars(parser.parse_args()))
