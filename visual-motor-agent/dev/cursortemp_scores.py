"""Task 00441. Separate sampling from familiarity, then compare unassisted play to Trace."""
import argparse
import json
from pathlib import Path

import numpy as np

from cursor_check import array, check_layouts, require, trials
import cursorblock_check as block
from cursorblock_scores import events
from cursorblock_world import TICKS
from cursorboost_scores import PRACTICE, checkpoint, matched
from cursortrace_scores import compare, games, new_arm
from cursortrace_stability import overlap
from folio_eval import archive
from movecheck import SOURCE
from ratecontrol_check import manifest, verified
import square_check

TRACE = "e80b6e0e2ca3658af68e43ed9d8f8e9f166ca09d450c7f6ee073036506194f07"
ARMS = ("Low", "Medium", "Adaptive")


def schedule(arm, starts, repeated):
    """Use only outcomes through the preceding turn, discarding them at a boundary."""
    if arm == "Repeat":
        return .05 * np.r_[False, repeated[:-1] & ~starts[1:]]
    if arm != "Adaptive":
        return np.full(len(starts), {"Trace": 0., "Low": .03, "Medium": .05}[arm])
    levels = np.empty(len(starts), int)
    level = 1
    for i in range(len(levels)):
        if starts[i]:
            level = 1
        levels[i] = level
        level = min(5, level+2) if repeated[i] else max(1, level-1)
    return levels / 100


def sampling(arm, data, flags):
    proposed, actions = data["proposed"], data["actions"]
    n = len(actions)
    temp = schedule(arm, flags["starts"], data["repeated"])
    if arm == "Trace":
        greedy = actions
    else:
        greedy = array(data["greedy"], (n,), "S1", "greedy")
        np.testing.assert_array_equal(data["temperature"], temp, strict=True)
        draws = np.random.default_rng(44101).random(n)
        np.testing.assert_array_equal(data["uniform"], draws, strict=True)
    adjusted = greedy != proposed
    sampled = actions != greedy
    require(not (sampled & (temp == 0)).any(), "Action differs from greedy on an unsampled turn")
    changed = actions != proposed
    after = flags["after_collision"]
    last = np.roll(actions, 1)
    return dict(adjusted=int(adjusted.sum()), sampled=int(sampled.sum()), changed=int(changed.sum()),
                restored=int((sampled & ~changed).sum()),
                third_choice=int((sampled & adjusted & changed).sum()),
                after_collision=int(after.sum()), sampled_after=int((sampled & after).sum()),
                repeated_after=int(((actions == last) & after).sum()),
                greedy_repeat_after=int(((greedy == last) & after).sum()),
                temperature_counts={f"{i/100:.2f}": int((temp == i/100).sum()) for i in range(6)},
                mean_temperature=float(temp.mean()))


def recount(folder, arm):
    # Every arm retains the rate and reward trace of vm-00425 Trace.
    result = new_arm(folder, "Trace")
    keys = ("before", "after", "actions", "proposed", "reset", "familiarity", "repeated")
    if arm != "Trace":
        keys += ("temperature", "uniform", "greedy")
    with np.load(folder/"stream.npz", allow_pickle=False) as f:
        data = {k: f[k] for k in keys}
    counts = sampling(arm, data, events(data))
    live = result["live"]["all"]
    require(counts["changed"] == live["overrides"] and
            counts["after_collision"] == live["after_collision"] and
            counts["repeated_after"] == live["after_collision"]-live["change_after"],
            "Inconsistent action totals")
    result["sampling"] = counts
    return result


def run(out, parent, practice, trace):
    manifest(parent, SOURCE)
    files, prior = manifest(practice, PRACTICE), manifest(trace, TRACE)
    info = json.loads(verified(practice, files, "practice/info.json").read_text())
    old = json.loads(verified(trace, prior, "summary.json").read_text())
    require(info["parent"] == SOURCE and info["number"] == 423 and old["number"] == 425,
            "Different source runs")
    verified(trace, prior, "arms/Trace/stream.npz")
    folders = {"Trace": trace/"arms/Trace", **{name: out/"arms"/name for name in ARMS}}
    arms = {}
    for name, folder in folders.items():
        arms[name] = recount(folder, name)
        print(name, arms[name]["sampling"], flush=True)
    baseline = old["arms"]["Trace"]
    for key in ("live", "eligibility", "exposure"):
        require(arms["Trace"][key] == baseline[key], f"Different archived {key}")
    arms["Trace"]["scores"] = baseline["scores"]

    starts, _ = trials()
    check_layouts(starts)
    fixtures = starts, square_check.render(), square_check.lights(), block.lights()
    differences = {f"{name}_vs_Trace": {} for name in ARMS}
    navigation = {}
    detours = {name: [] for name in arms}
    for tick in TICKS:
        t = str(tick)
        for prefix in ("", "block_"):
            verified(trace, prior, f"arms/Trace/forecasts/{prefix}{t}.npz")
        control = old["arms"]["Constant"]["scores"][t]
        wins, navigation[t] = {}, {}
        for name, folder in folders.items():
            if name != "Trace":
                # The vm-00423 fixtures and raw tick-zero predictions are common to all arms.
                ref, row, _ = checkpoint(folder, tick, fixtures, practice, files, control)
                require(ref == control, "Different archived practice scores")
                arms[name]["scores"][t] = row
            row = arms[name]["scores"][t]
            wins[name], navigation[t][name] = games(folder, tick, row)
            detours[name].append(wins[name]["axial"])
            print(name, t, "empty pairs", row["held"]["second"], "block hits", row["block"]["hit"],
                  "three-turn pairs", row["paired"]["three"], "detours", row["axial"]["hit"], flush=True)
        for name in ARMS:
            differences[f"{name}_vs_Trace"][t] = {
                k: matched(flags, wins[name][k]) for k, flags in wins["Trace"].items()}
    decisions = {f"{name}_vs_Trace": compare(arms, name, "Trace") for name in ARMS}
    result = dict(number=426, arms=arms, matched=differences, decision=decisions)
    stability = {name: overlap(np.stack(values)) for name, values in detours.items()}
    archive(out/"stability.json", dict(ticks=list(TICKS), arms=stability), False)
    archive(out/"arrivals.json", navigation, False)
    archive(out/"summary.json", result, False)
    print("Verified", decisions, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "practice", "trace"):
        parser.add_argument("--"+flag, type=Path, required=True)
    run(**vars(parser.parse_args()))
