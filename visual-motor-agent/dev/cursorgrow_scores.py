"""Task 00450. Audit actual board exposure and track transfer from the point of growth."""
import argparse
import json
from pathlib import Path

import numpy as np

from cursor_check import array, check_layouts, demonstration, distance, move, require, teacher, trials
import cursorblock_check as block
from cursorblock_scores import diagnostic, events, on_route
from cursorboost_arrival import arrivals
from cursorboost_scores import AXIAL, matched, outcomes
from cursorcold_scores import tests
from cursorgrow import END, PARENT, READOUT, SEED, START, TICKS
from cursorpractice_scores import paired
from cursorstretch_routes import forced
from cursorteach_eval import totals
from folio_eval import archive
from ratecontrol_check import manifest, verified
import square_check


def exposure(boards, held):
    """A layout is a full cursor, target, block triple. A combination omits the cursor."""
    c, g, b = boards.astype(np.int32).T
    require(((boards >= 0) & (boards < 36)).all() and (c != b).all() and (g != b).all(),
            "Illegal board in exposure audit")
    pair = 36*c+g
    combination = 36*g+b
    triple = 36*pair+b
    reserved = ((g ^ 1) == b) | (((g//6 ^ 1)*6+g % 6) == b)
    held_pair = held[c, g]
    horizontal, vertical = forced(boards)
    blocked = on_route(boards)
    require((~(horizontal | vertical) | blocked).all(), "Forced detour off reference route")
    result = dict(n=len(boards), layouts=len(np.unique(triple)), combinations=len(np.unique(combination)),
                  cursor_targets=len(np.unique(pair)), at_target=int((c == g).sum()),
                  held=int(held_pair.sum()), held_pairs=len(np.unique(pair[held_pair])),
                  reserved=int(reserved.sum()), reserved_combinations=len(np.unique(combination[reserved])))
    for key, mask in (("on_route", blocked), ("horizontal", horizontal), ("vertical", vertical)):
        result[key] = int(mask.sum())
        result[key+"_layouts"] = len(np.unique(triple[mask]))
        result[key+"_adjacent"] = int((mask & (distance(g, b) == 1)).sum())
    return result


def partition(before, after, starts, reset, held, practice):
    """Starts are first decisions on each target. A rendered successor need not be used next."""
    require((~reset | starts).all(), "Reset without new target")
    groups = dict(starts=before[starts], intermediate=before[~starts], all=before, feedback=after)
    result = {name: exposure(boards, held) for name, boards in groups.items()}
    result.update(fresh=int(reset.sum()), after_click=int((starts & ~reset).sum()),
                  clicks=int((before[:, 1] != after[:, 1]).sum()))
    for name in ("all", "feedback"):
        require(not result[name]["reserved"], "Reserved target and block in training")
        if practice:
            require(not result[name]["held"] and not result[name]["on_route"],
                    "Held cursor pair or obstructed demonstration route")
    return result


def practice_boards(teach, blocks):
    """Compute target starts over the unbroken recording before slicing it in halves."""
    c, g, next_g, fresh = teach.astype(np.int16).T
    b, next_b = blocks.T
    hit = c == g
    require(np.array_equal(hit, g != next_g) and np.array_equal(hit, b != next_b),
            "Unexpected target change")
    reset = fresh.astype(bool)
    starts = reset | np.r_[False, hit[:-1]]
    before = np.column_stack((c, g, b))
    after = np.column_stack((move(c, teacher(c, g)), next_g, next_b))
    carry = ~reset[1:]
    require(np.array_equal(before[1:][carry], after[:-1][carry]), "Broken demonstration sequence")
    return before, after, starts, reset


def coverage(out, parent, files, starts, legal):
    held = np.zeros((36, 36), bool)
    held[tuple(starts[:180, :2].T)] = True
    with (np.load(out/"demos.npz", allow_pickle=False) as src,
          np.load(verified(parent, files, "demos.npz"), allow_pickle=False) as prior):
        teach = array(src["teach"], (END, 4), np.uint8, "practice")
        blocks = array(src["blocks"], (END, 2), np.uint8, "blocks")
        for key, x in (("teach", teach), ("blocks", blocks)):
            np.testing.assert_array_equal(x[:START], prior[key], strict=True)
    demonstration(teach, SEED, starts, legal)
    recording = practice_boards(teach, blocks)
    require(not recording[2][START], "Expected the current target to carry across growth")
    result = {}
    for label, span in (("first", slice(START)), ("second", slice(START, END)), ("full", slice(END))):
        result[label] = partition(*(x[span] for x in recording), held, True)
    path = verified(parent, files, "arms/Ramp/stream.npz")
    with np.load(path, allow_pickle=False) as src:
        data = {k: src[k] for k in ("before", "after", "reset", "actions", "proposed",
                                    "repeated", "familiarity")}
    require(len(data["before"]) == START, "Incomplete vm-00432 Ramp stream")
    flags = events(data)
    result["play"] = partition(data["before"], data["after"], flags["starts"], data["reset"], held, False)
    for key, item in result.items():
        print("Exposure", key, "starts", item["starts"], "all", item["all"], flush=True)
    return result


def score(folder, t, fixtures, reference, student):
    # Use the vm-00432 readers for both roles. Their forecast directories differ.
    row, empty, obstacle = tests(folder, t, fixtures, reference)
    boards, actions, hit = (obstacle[k] for k in ("boards", "actions", "hit"))
    g = obstacle["starts"][:, 1]
    wrong = (actions == b"C") & (boards[:, :-1, 0] != g[:, None])
    if student:
        row["diagnostic"] = diagnostic(folder.parent, t)
    else:
        row["diagnostic"] = dict(premature=int(wrong.any(1).sum()))
    wins = outcomes(row, empty, obstacle)
    wins.update(first=empty["hit"][:180, 0] > 0, pairs=(hit[:72].reshape(36, 2) == 3).all(1),
                diagonal=hit[:72] > 0, bent=hit[216:] > 0)
    require(wins["first"].sum() == row["held"]["hit"] and wins["pairs"].sum() == row["paired"]["three"],
            "Wrong first or paired counts")
    horizontal, vertical = forced(obstacle["starts"])
    require(np.array_equal(np.flatnonzero(horizontal | vertical), np.arange(360)[AXIAL]),
            "Wrong detour ordering")
    for key, mask, headings in (("horizontal", horizontal, "LR"), ("vertical", vertical, "UD")):
        wins[key] = hit[mask] > 0
        count = int(wins[key].sum())
        require(mask.sum() == 72 and count == sum(row["directions"][k] for k in headings),
                "Wrong detour heading")
        row["directions"][key] = count
    blocked = on_route(obstacle["starts"])
    wins.update(blocked=hit[blocked] > 0, free=hit[~blocked] > 0)
    row["routes"] = dict(direction=paired(obstacle["starts"], boards, hit),
                         blocked=int(wins["blocked"].sum()), free=int(wins["free"].sum()))
    row["arrivals"] = arrivals(boards, actions)
    require(row["arrivals"]["immediate"]+row["arrivals"]["delayed"] == row["block"]["hit"]
            and row["arrivals"]["wrong"] == row["wrong_click"], "Unmatched obstacle clicks")
    # The paired outcome has two paths per test case. All other keys have one.
    paths = dict(empty=empty["actions"][:180], block=actions, axial=actions[AXIAL],
                 horizontal=actions[horizontal], vertical=actions[vertical],
                 pairs=actions[:72].reshape(36, 2, -1), diagonal=actions[:72],
                 bent=actions[216:], blocked=actions[blocked], free=actions[~blocked])
    print(folder, t, totals(empty, obstacle), row["directions"], flush=True)
    return row, wins, paths


def comparison(initial, current):
    _, old, old_paths = initial
    _, now, now_paths = current
    changes = {key: matched(old[key], now[key]) for key in old}
    for key, paths in now_paths.items():
        diff = paths != old_paths[key]
        item = changes[key]
        changed = diff.reshape(len(diff), -1).any(1)
        require((~(old[key] ^ now[key]) | changed).all(), "Changed result despite the same path")
        item.update(changed_opening=int(diff[..., 0].reshape(len(diff), -1).any(1).sum()),
                    changed_path=int(changed.sum()),
                    changed_path_both_won=int((changed & old[key] & now[key]).sum()))
    return changes


def trend(checks):
    """Track net score and the fates of original wins separately at each sampled checkpoint."""
    ticks = sorted(checks)
    first, end = ticks[0], ticks[-1]
    scores = {t: int(checks[t].sum()) for t in ticks}
    low, high = min(ticks, key=scores.get), max(ticks, key=scores.get)

    def recover(threshold):
        if scores[low] < threshold:
            return next((t for t in ticks if t > low and scores[t] >= threshold), None)

    initial = checks[first]
    missing = initial & ~checks[low]
    always = np.logical_and.reduce([checks[t] for t in ticks])
    return dict(start=scores[first], end=scores[end], worst=scores[low], worst_tick=low,
                best=scores[high], best_tick=high, drop=scores[first]-scores[low],
                rebound=scores[end]-scores[low], back_to_start_tick=recover(scores[first]),
                back_to_171_tick=recover(171) if len(initial) == 180 else None,
                always=int(always.sum()), lost_at_worst=int(missing.sum()),
                regained_by_end=int((missing & checks[end]).sum()),
                still_lost=int((missing & ~checks[end]).sum()))


def decision(scores):
    start = scores[str(START)]["block"]["hit"]
    checks = {}
    for tick in TICKS[-2:]:
        row = scores[str(tick)]
        checks[str(tick)] = dict(empty=row["held"]["second"], block_gain=row["block"]["hit"]-start,
                                 axial=row["axial"]["hit"])
    return dict(checks=checks, retained=all(x["empty"] >= 171 for x in checks.values()),
                improved=all(x["block_gain"] >= 18 for x in checks.values()),
                transfer=all(x["axial"] >= 12 for x in checks.values()))


def read(out, parent, files, role, fixtures):
    student = role == "student"
    sub = "demos/Ramp/forecasts" if student else "teachers/Ramp"
    age = START if student else 0
    for prefix in ("", "block_"):
        verified(parent, files, f"{sub}/{prefix}{age}.npz")
    reference = parent/sub, age
    return {t: score(out/sub, t, fixtures, reference if t == START else None, student)
            for t in (TICKS if student else READOUT)}


def run(out, parent):
    files = manifest(parent, PARENT)
    starts, legal = trials()
    check_layouts(starts)
    fixtures = starts, square_check.render(), square_check.lights(), block.lights()
    result = dict(number=435, coverage=coverage(out, parent, files, starts, legal), matched={})
    checks = {}
    for role in ("student", "teacher"):
        rows = checks[role] = read(out, parent, files, role, fixtures)
        result[role] = {str(t): data[0] for t, data in rows.items()}
        result["matched"][role] = {str(t): comparison(rows[START], value) for t, value in rows.items()}
    result["matched"]["student_vs_teacher"] = {
        str(t): comparison(checks["teacher"][t], checks["student"][t]) for t in READOUT}
    scores = checks["student"]
    result["trend"] = {key: trend({t: data[1][key] for t, data in scores.items()})
                       for key in scores[START][1]}
    result["decision"] = decision(result["student"])
    archive(out/"summary.json", result, False)
    print("Decision", result["decision"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "parent"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(**vars(parser.parse_args()))
