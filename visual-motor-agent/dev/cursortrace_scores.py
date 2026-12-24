"""Task 00440. Recount navigation, later clicks and the movements credited on a hit."""
import argparse
import json
from pathlib import Path

import numpy as np

from cursor_check import check_layouts, require, trials
import cursorblock_check as block
from cursorblock_scores import events, live
from cursorblock_world import END, TICKS
from cursorboost_arrival import arrivals
from cursorboost_scores import PRACTICE, checkpoint, decision, matched, outcomes
from cursorpractice_scores import responses
from folio_eval import archive
from movecheck import SOURCE
from ratecontrol_check import manifest, verified
import square_check

BOOST = "ff8cd5b5fec68ef0f33d9a9be9ab41a994869a05d0998d266d2e83412dca08ec"
RATES = {"Mean": 3.2028e-6, "Trace": 3.e-6}
PAIRS = (("Trace", "Constant"), ("Mean", "Boost"), ("Trace", "Mean"))


def eligibility(flags, credit, strength):
    """Read each successful path backwards, stopping at the new target or timeout."""
    hits = np.flatnonzero(flags["hits"])
    moves, clear = flags["cursor_moved"], flags["goals"]
    n = len(clear)
    start = np.maximum.accumulate(np.where(flags["starts"], np.arange(n), 0))
    require(not moves[hits].any() and (hits-start[hits] <= 11).all(), "Impossible hit")
    lag = np.arange(1, 12)
    turn = hits[:, None]-lag
    valid = (turn >= start[hits, None]) & moves[turn.clip(min=0)]
    weight = valid * .75**(lag-1)
    mass = weight.sum(axis=1)
    require((mass > 0).all(), "Hit without an earlier movement")
    expected = np.zeros((n, 3), np.float32)
    expected[:, 0], expected[:, 1] = moves, clear
    expected[hits, 2] = strength / mass
    np.testing.assert_array_equal(credit, expected, strict=True)
    credited = turn[valid] if strength else np.empty(0, int)
    require(len(np.unique(credited)) == len(credited), "Credit reused across targets")
    # Normalize within each successful attempt first. A long path contributes one hit.
    delay = (lag*weight).sum(axis=1)/mass
    return dict(hits=len(hits), timeouts=int(flags["timeouts"].sum()),
                movements=int(moves.sum()), successful_movements=int(valid.sum()),
                credited_hits=int(np.count_nonzero(credit[:, 2])),
                credited_movements=len(credited),
                credited_overrides=int(flags["overrides"][credited].sum()),
                credited_reversals=int(flags["reversals"][credited].sum()),
                mean_lag=float(delay.mean()) if len(credited) else None)


def new_arm(folder, arm):
    play = live(folder)
    play["responses"] = responses(folder, play)
    with np.load(folder/"stream.npz", allow_pickle=False) as f:
        flags = events({k: f[k] for k in ("before", "after", "actions", "proposed", "reset",
                                          "familiarity", "repeated")})
        np.testing.assert_array_equal(f["rates"], np.full(END, RATES[arm], np.float32), strict=True)
        stats = eligibility(flags, f["credit"], .5 if arm == "Trace" else 0.)
    require(stats["hits"] == play["all"]["hits"] and stats["timeouts"] == play["all"]["timeouts"],
            "Inconsistent completion counts")
    return dict(live=play, eligibility=stats, exposure=dict(mean_rate=RATES[arm]), scores={})


def games(folder, t, row, files=None):
    def read(name):
        key = f"arms/Explorer/forecasts/{name}"
        source = verified(folder, files, key) if files else folder/"forecasts"/name
        with np.load(source, allow_pickle=False) as f:
            return {k: f[k] for k in ("starts", "hit", "boards", "actions")}

    empty, obstacle = read(f"{t}.npz"), read(f"block_{t}.npz")
    item = arrivals(obstacle["boards"], obstacle["actions"])
    require(item["immediate"]+item["delayed"] == row["block"]["hit"]
            and item["wrong"] == row["wrong_click"], "Click counts disagree")
    return outcomes(row, empty, obstacle), item


def compare(arms, test, ref):
    """Preserve the vm-00424 pass criteria. Positive differences favor test."""
    result = decision(dict(Constant=arms[ref], Boost=arms[test]))
    floors = result["floors"]
    result["floors"] = {ref: floors["Constant"], test: floors["Boost"]}
    return result


def run(out, parent, practice, boost):
    manifest(parent, SOURCE)
    files, prior = manifest(practice, PRACTICE), manifest(boost, BOOST)
    info = json.loads(verified(practice, files, "practice/info.json").read_text())
    old = json.loads(verified(boost, prior, "summary.json").read_text())
    require(info["parent"] == SOURCE and info["number"] == 423 and old["number"] == 424,
            "Different source runs")
    arms = old["arms"]
    require(arms["Boost"]["exposure"]["mean_rate"] == RATES["Mean"], "Incorrect mean rate")
    for name in RATES:
        arms[name] = new_arm(out/"arms"/name, name)
        print(name, arms[name]["eligibility"], flush=True)
    starts, _ = trials()
    check_layouts(starts)
    fixtures = starts, square_check.render(), square_check.lights(), block.lights()
    differences = {f"{a}_vs_{b}": {} for a, b in PAIRS}
    navigation = {}
    for tick in TICKS:
        t = str(tick)
        control = arms["Constant"]["scores"][t]
        for name in RATES:
            ref, row, _ = checkpoint(out/"arms"/name, tick, fixtures, practice, files, control)
            require(ref == control, "Different archived constant scores")
            arms[name]["scores"][t] = row
            print(name, t, "empty pairs", row["held"]["second"], "block hits", row["block"]["hit"],
                  "three-turn pairs", row["paired"]["three"], "detours", row["axial"]["hit"], flush=True)
        wins, navigation[t] = {}, {}
        for name, data in arms.items():
            root, entries = {"Constant": (practice, files), "Boost": (boost, prior)}.get(
                name, (out/"arms"/name, None))
            wins[name], navigation[t][name] = games(root, tick, data["scores"][t], entries)
        for test, ref in PAIRS:
            differences[f"{test}_vs_{ref}"][t] = {
                k: matched(wins[ref][k], wins[test][k]) for k in wins[ref]}
    decisions = {f"{a}_vs_{b}": compare(arms, a, b) for a, b in PAIRS}
    result = dict(number=425, arms=arms, matched=differences, decision=decisions)
    archive(out/"arrivals.json", navigation, False)
    archive(out/"summary.json", result, False)
    print("Verified", decisions, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "practice", "boost"):
        parser.add_argument("--"+flag, type=Path, required=True)
    run(**vars(parser.parse_args()))
