"""Task 00438. Separate visual tolerance, transfer from practice and later acquisition."""
import argparse
import json
from pathlib import Path

import numpy as np

import cursorblock_scores as base
from cursor_check import require
from cursorblock_world import ARMS, TICKS
from cursorpractice_check import BLOCKS, CLEAR, recount
from folio_eval import archive
from movecheck import SOURCE
from ratecontrol_check import manifest, verified


def paired(starts, boards, hit):
    """Require a correct response to both obstacle placements for the same goal."""
    c, g, b = starts[:72].astype(np.int16).T
    dx = (g % 6-c % 6)[::2]
    dy = (g//6-c//6)[::2]
    require((np.abs(dx) == 1).all() and (np.abs(dy) == 1).all(), "Expected diagonal pairs")
    first = (boards[:72, 1, 0].reshape(36, 2) == b.reshape(36, 2)[:, ::-1]).all(1)
    three = (hit[:72].reshape(36, 2) == 3).all(1)
    result = {}
    for name, y, x in (("UL", -1, -1), ("UR", -1, 1), ("DL", 1, -1), ("DR", 1, 1)):
        group = (dy == y) & (dx == x)
        require(group.sum() == 9, "Unbalanced direction")
        result[name] = dict(first=int(first[group].sum()), three=int(three[group].sum()))
    return result


def breakdown(folder, t, row):
    with np.load(folder/f"forecasts/block_{t}.npz", allow_pickle=False) as f:
        starts, hit, boards = f["starts"], f["hit"], f["boards"]
    by_direction = paired(starts, boards, hit)
    for key in ("first", "three"):
        require(sum(r[key] for r in by_direction.values()) == row["paired"][key],
                "Pair counts do not agree")
    on = base.on_route(starts)
    require(on.sum() == 324 and on[:72:2].all() and not on[1:72:2].any(),
            "Unexpected reference route mix")
    return dict(direction=by_direction, blocked=int((hit[on] > 0).sum()),
                free=int((hit[~on] > 0).sum()))


def responses(folder, live):
    """A controller override and a learned change are different observations."""
    with np.load(folder/"stream.npz", allow_pickle=False) as src:
        data = {k: src[k] for k in ("before", "after", "actions", "proposed", "reset", "repeated",
                                    "familiarity")}
    flags = base.events(data)
    rows = np.flatnonzero(flags["after_collision"])
    repeats = data["proposed"][rows] == data["actions"][rows-1]
    chosen = data["actions"][rows] == data["actions"][rows-1]
    require(len(rows) == live["all"]["after_collision"] and
            int((~chosen).sum()) == live["all"]["change_after"], "Wrong collision indices")
    return dict(repeated_proposal=int(repeats.sum()), overrides=int(flags["overrides"][rows].sum()),
                redirected=int((repeats & ~chosen).sum()))


def checkpoint(folder, t, parent, files, blocks, prior):
    row = recount(folder, t, parent, files, blocks, prior)
    row["diagnostic"] = base.diagnostic(folder, t)
    row["routes"] = breakdown(folder, t, row)
    if t in CLEAR:
        require(row["clear"]["empty_hit"] == row["held"]["hit"], "Changed matched empty games")
        with np.load(folder/f"forecasts/clear_{t}.npz", allow_pickle=False) as now:
            with np.load(folder/f"forecasts/prior_clear_{t}.npz", allow_pickle=False) as old:
                np.testing.assert_array_equal(now["starts"], old["starts"], strict=True)
                old_hit, new_hit = (x["hit"] > 0 for x in (old, now))
        row["practice_gain"] = dict(gained=int((new_hit & ~old_hit).sum()),
                                    lost=int((old_hit & ~new_hit).sum()))
    return row


def decision(arms):
    result = base.decide(arms)
    initial = arms["Ordinary"]["scores"]["0"]
    value = initial["clear"]["hit"]
    gain = value - initial["prior_clear"]["hit"]
    require(gain == initial["practice_gain"]["gained"]-initial["practice_gain"]["lost"],
            "Inconsistent matched improvement")
    result.update(clear_clicks=value, clear_gain=gain, visual_tolerance=value >= 144 and gain >= 18)
    return result


def run(out, parent, blocks):
    files = manifest(parent, SOURCE)
    prior = manifest(blocks, BLOCKS)
    old = json.loads(verified(blocks, prior, "summary.json").read_text())
    require(old["number"] == 422, "Wrong comparison archive")
    arms = {}
    for name in ARMS:
        folder = out/"arms"/name
        live = base.live(folder)
        live["responses"] = responses(folder, live)
        require(name != "Ordinary" or live["all"]["overrides"] == 0, "Assisted control")
        rows = {}
        for t in TICKS:
            row = checkpoint(folder, t, parent, files, blocks, prior)
            if t in CLEAR:
                require(row["prior_clear"]["empty_hit"] == old["arms"][name]["scores"][str(t)]["held"]["hit"],
                        "Incorrect previous checkpoint")
            rows[str(t)] = row
            print(name, t, "empty pairs", row["held"]["second"], "block hits", row["block"]["hit"],
                  "three-turn pairs", row["paired"]["three"], "detours", row["axial"]["hit"], flush=True)
        arms[name] = dict(live=live, scores=rows)
    result = dict(number=423, arms=arms, prior=old, decision=decision(arms))
    archive(out/"summary.json", result, False)
    print("Verified", result["decision"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "blocks"):
        p.add_argument("--"+flag, type=Path, required=True)
    run(**vars(p.parse_args()))
