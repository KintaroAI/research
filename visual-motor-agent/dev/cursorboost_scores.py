"""Task 00439. Compare live clicks and unassisted play to the archived Explorer."""
import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from cursor_check import array, check_layouts, require, trials
import cursorblock_check as block
from cursorblock_scores import diagnostic, live
from cursorblock_world import END, TICKS
from cursorpractice_scores import breakdown, responses
from deepgrowth_scores import identical
from folio_eval import archive
from movecheck import SOURCE
from ratecontrol_check import manifest, verified
from selfplay_scores import all_moves
import square_check

PRACTICE = "3d0ea99abe9466444af071539495702d7a26fbc1a5003114e5152513a3024328"
LATE = ("75000", "100000")
AXIAL = slice(72, 216)


def exposure(hit, wrong, rates):
    """Count each high-rate update once even when two clicks are close together."""
    n = len(hit)
    array(hit, (n,), bool, "success")
    array(wrong, (n,), bool, "failed click")
    require(n and not (hit & wrong).any(), "Inconsistent clicks")
    triggers = hit if rates is not None else np.zeros(n, bool)
    covered = np.convolve(triggers, np.ones(4, int))[:n]
    raised = covered > 0
    if rates is not None:
        expected = np.where(raised, 4.5e-6, 3.e-6).astype(np.float32)
        np.testing.assert_array_equal(rates, expected, strict=True)
    count = int(raised.sum())
    return dict(base=n-count, boosted=count, triggers=int(triggers.sum()),
                renewals=int((triggers & (covered > 1)).sum()),
                following=int((raised & ~hit).sum()), wrong_click=int((raised & wrong).sum()),
                fraction=count/n, mean_rate=((n-count)*3.e-6 + count*4.5e-6)/n)


def matched(constant, boost):
    """Layout numbers start at one within each test, in the original test order."""
    for flags in (constant, boost):
        array(flags, (len(constant),), bool, "matched outcomes")
    gain = np.flatnonzero(boost & ~constant)+1
    loss = np.flatnonzero(constant & ~boost)+1
    return dict(gained=len(gain), lost=len(loss), both=int((constant & boost).sum()),
                neither=int((~constant & ~boost).sum()), gained_ids=gain.tolist(), lost_ids=loss.tolist())


def outcomes(row, empty, obstacles):
    """Group by the goal relative to the initial cursor, regardless of the first move."""
    hits = obstacles["hit"] > 0
    games = dict(block=hits, axial=hits[AXIAL], empty=empty["hit"][:180, 1] > 0)
    for test, key, field in (("block", "block", "hit"), ("axial", "axial", "hit"),
                             ("empty", "held", "second")):
        require(games[test].sum() == row[key][field], f"Different totals for {test}")
    c, g, _ = obstacles["starts"][AXIAL].astype(np.int16).T
    dy, dx = g//6-c//6, g % 6-c % 6
    masks = (dy < 0, dy > 0, dx < 0, dx > 0)
    require(((dx == 0) ^ (dy == 0)).all() and all(m.sum() == 36 for m in masks),
            "Unbalanced detour starts")
    row["directions"] = {d: int(games["axial"][m].sum()) for d, m in zip("UDLR", masks, strict=True)}
    pos = obstacles["boards"][:, :-1]
    wrong = (obstacles["actions"] == b"C") & (pos[:, :, 0] != pos[:, :, 1])
    require(wrong.any(1).sum() == row["diagnostic"]["premature"], "Wrong click totals")
    row["wrong_click"] = int(wrong.sum())
    return games


def checkpoint(folder, t, fixtures, practice, files, old):
    starts, images, lighting, noise = fixtures

    def read(name):
        path = verified(practice, files, "arms/Explorer/forecasts/"+name)
        with np.load(folder/"forecasts"/name, allow_pickle=False) as f:
            current = dict(f)
        with np.load(path, allow_pickle=False) as source:
            if t == 0:
                identical(dict(source), current)
            np.testing.assert_array_equal(source["starts"], current["starts"], strict=True)
            ref = {k: source[k] for k in ("starts", "hit", "boards", "actions")}
        return ref, current

    ref_empty, empty = read(f"{t}.npz")
    ref_blocks, obstacles = read(f"block_{t}.npz")
    row = square_check.recount(empty, starts, images, lighting)
    row["held"]["correct_moves"] = all_moves(empty["boards"], empty["actions"], row["held"])
    row.update(block.recount_blocks(obstacles, images, noise))
    row["diagnostic"] = diagnostic(folder, t)
    row["routes"] = breakdown(folder, t, row)
    ref = {key: old[key] for key in row}
    first = outcomes(ref, ref_empty, ref_blocks)
    second = outcomes(row, empty, obstacles)
    return ref, row, {k: matched(first[k], second[k]) for k in first}


def decision(arms):
    def rate(arm):
        counts = arms[arm]["live"]["all"]
        return Fraction(counts["hits"], counts["goals"])

    gain = rate("Boost")-rate("Constant")
    control, boost = (arms[name]["scores"] for name in ("Constant", "Boost"))
    require(control["0"] == boost["0"], "Unequal starting tests")
    late = {}
    for t in LATE:
        a, b = control[t], boost[t]
        late[t] = dict(block=b["block"]["hit"]-a["block"]["hit"],
                       detours=b["axial"]["hit"]-a["axial"]["hit"],
                       empty=b["held"]["second"]-a["held"]["second"])
    inference = all(x["block"] >= 18 for x in late.values())
    guards = all(x["detours"] >= 0 and x["empty"] >= -9 for x in late.values())
    floors = {}
    for name, data in arms.items():
        scores = data["scores"]
        floors[name] = dict(retained=all(scores[t]["held"]["second"] >= 144 for t in LATE),
                            anticipates=all(scores[t]["paired"]["three"] >= 18 for t in LATE))
    return dict(live_gain_pp=float(100*gain), live=gain >= Fraction(1, 20), late=late,
                inference=inference, guards=guards, guarded_inference=inference and guards, floors=floors)


def run(out, parent, practice):
    manifest(parent, SOURCE)
    files = manifest(practice, PRACTICE)
    info = json.loads(verified(practice, files, "practice/info.json").read_text())
    old = json.loads(verified(practice, files, "summary.json").read_text())
    require(info["parent"] == SOURCE and info["number"] == old["number"] == 423, "Wrong practice")
    ref = old["arms"]["Explorer"]
    folder = out/"arms"/"Explorer"
    play = live(folder)
    play["responses"] = responses(folder, play)
    with np.load(folder/"stream.npz", allow_pickle=False) as stream:
        cursor, target, _ = stream["before"].T
        clicks = stream["actions"] == b"C"
        pulse = exposure(clicks & (cursor == target), clicks & (cursor != target), stream["rates"])
    require(pulse["triggers"] == play["all"]["hits"], "Different click counts")
    none = np.zeros(END, bool)
    constant = dict(live=ref["live"], exposure=exposure(none, none, None), scores={})
    boost = dict(live=play, exposure=pulse, scores={})
    arms = dict(Constant=constant, Boost=boost)
    starts, _ = trials()
    check_layouts(starts)
    fixtures = starts, square_check.render(), square_check.lights(), block.lights()
    changes = {}
    for t in TICKS:
        key = str(t)
        a, b, changes[key] = checkpoint(folder, t, fixtures, practice, files, ref["scores"][key])
        constant["scores"][key], boost["scores"][key] = a, b
        for name, row in (("Constant", a), ("Boost", b)):
            print(name, t, "empty pairs", row["held"]["second"], "block hits", row["block"]["hit"],
                  "three-turn pairs", row["paired"]["three"], "detours", row["axial"]["hit"], flush=True)
    result = dict(number=424, arms=arms, matched=changes, decision=decision(arms))
    archive(out/"summary.json", result, False)
    print("Verified", result["decision"], pulse, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "practice"):
        parser.add_argument("--"+flag, type=Path, required=True)
    run(**vars(parser.parse_args()))
