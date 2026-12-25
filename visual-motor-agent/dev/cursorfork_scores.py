"""Task 00448. Count frozen detours, changes on matched trials and failure modes."""
import argparse
import json
from pathlib import Path

import numpy as np

from cursor_check import array, distance, move, require
from cursorfork import ARMS, LIMIT, MODES, PARENT, REPS, SETS, TICK
from cursorstretch_routes import forced
from folio_eval import archive
from ratecontrol_check import manifest, verified

AXES = ("horizontal", "vertical")
PAIRS = (("reset_on", "reset_off"), ("carry_on", "carry_off"), ("carry_off", "reset_off"),
         ("carry_on", "reset_on"), ("carry_on", "reset_off"))


def change(after, before):
    """Count absolute changes, rescue of previously missed trials, and net gain separately."""
    require(after.shape == before.shape and after.ndim == 1 and
            after.dtype == before.dtype == np.bool_, "Expected paired binary outcomes")
    missed = int((~before).sum())
    gain, loss = int((after & ~before).sum()), int((before & ~after).sum())
    return dict(n=len(after), before=int(before.sum()), after=int(after.sum()),
                gained=gain, lost=loss, both=int((after & before).sum()), neither=missed-gain,
                pp=100*(gain-loss)/len(after) if len(after) else None,
                rescued_pct=100*gain/missed if missed else None,
                rescued_half=2*gain >= missed if missed else None,
                net_half=2*(gain-loss) >= missed if missed else None)


def winner(scores):
    maximum = scores.max(axis=-1, keepdims=True)
    return np.where((scores == maximum).sum(-1) == 1,
                    np.array(list("UDLRC"), "S1")[scores.argmax(-1)], b"?")


def first(flags):
    return np.where(flags.any(axis=1), 1+flags.argmax(axis=1), 0)


def events(starts, data, visits):
    """Count trial outcomes from command brightness and actual moves, excluding padding."""
    n = len(starts)
    scores, levels = (array(data[key], (n, LIMIT, 5), np.float64, key)
                      for key in ("brightness", "familiarity"))
    require(((scores >= 0.) & (scores <= 1.) & (levels >= 0.) & np.isfinite(levels)).all(),
            "Invalid command score")
    boards = array(data["boards"], (n, LIMIT+1, 3), np.int16, "boards")
    actions, proposed = (array(data[key], (n, LIMIT), "S1", key)
                         for key in ("actions", "proposed"))
    hit = array(data["hit"], (n,), np.int16, "hit")
    played = actions != b""
    require(np.array_equal(starts, boards[:, 0]) and
            np.array_equal(played, np.arange(LIMIT) < np.where(hit, hit, LIMIT)[:, None]),
            "Wrong starts or attempt boundaries")
    np.testing.assert_array_equal(winner(scores)[played], proposed[played])
    np.testing.assert_array_equal(winner(scores-.18*levels if visits else scores)[played], actions[played])
    c, g, b = boards[:, :-1].transpose(2, 0, 1)
    click = (actions == b"C")
    arrival = (c == g) & played
    require(np.array_equal(first(click & arrival), hit), "Unconfirmed success")
    dest = move(c, actions)
    collision = (dest == b) & played
    require(np.array_equal(np.where(collision, c, dest)[played], boards[:, 1:, 0][played]) and
            np.array_equal(boards[:, :-1, 1:][played], boards[:, 1:, 1:][played]),
            "Wrong feedback")
    override = actions != proposed
    won, bumped = hit > 0, collision.any(1)
    changed = override.any(1)
    reached = (boards[:, 1:, 0] == g[:, :1]).any(1)
    opportunity = arrival.any(1)
    shortest = distance(c[:, 0], g[:, 0])+3
    require((~won | (hit >= shortest)).all(), "Impossible detour")
    response = collision[:, :-1] & played[:, 1:]
    repeat = response & (proposed[:, 1:] == actions[:, :-1])
    return dict(hit=won, shortest=(hit == shortest), collided=bumped, recovered=won & bumped,
                clean=won & ~bumped, collisions=collision.sum(1), collision_turn=first(collision),
                responses=response.sum(1), repeat_proposal=repeat.sum(1),
                redirected=(repeat & override[:, 1:]).sum(1),
                wrong_click=(click & ~arrival).sum(1), never_reached=~reached,
                too_late=reached & ~opportunity, missed_click=opportunity & ~won,
                overrides=override.sum(1), changed=changed, changed_hits=won & changed,
                override_turn=first(override), opening=actions[:, 0])


def outcomes(data, rows, layout):
    subset = {k: v[rows] for k, v in data.items()}
    scores = {k: int(v.sum()) for k, v in subset.items() if k not in
              ("opening", "collision_turn", "override_turn")}
    for k in ("collision_turn", "override_turn"):
        # Entry zero counts trials with no such event. Entries 1 to 12 give its first turn.
        scores[k] = np.bincount(subset[k], minlength=LIMIT+1).tolist()
    require(sum(scores[k] for k in ("hit", "never_reached", "too_late", "missed_click")) == len(rows),
            "Incomplete failure partition")
    scores["layouts_any"] = len(np.unique(layout[subset["hit"]]))
    scores["layouts_all"] = len(np.unique(layout))-len(np.unique(layout[~subset["hit"]]))
    return scores


def group(inputs, modes, mask):
    rows = np.flatnonzero(mask)
    layout = np.unique(inputs["starts"][rows], axis=0, return_inverse=True)[1].reshape(-1)
    wins = {k: v["hit"][rows] for k, v in modes.items()}
    scores = {m: outcomes(modes[m], rows, layout) for m in MODES}
    pairs = {}
    for later, prior in PAIRS:
        row = change(wins[later], wins[prior])
        row["changed_opening"] = int((modes[later]["opening"][rows] != modes[prior]["opening"][rows]).sum())
        pairs[f"{later}_vs_{prior}"] = row
    interaction = None
    if len(rows):
        interaction = pairs["carry_on_vs_carry_off"]["pp"]-pairs["reset_on_vs_reset_off"]["pp"]
    contexts = len(set(zip(inputs["donor"][rows], inputs["origin"][rows], strict=True)))
    data = dict(n=len(rows), layouts=len(np.unique(layout)), carry_sources=contexts, modes=scores, pairs=pairs,
                interaction_pp=interaction)
    if (inputs["actual"] >= 0).all():
        actual = inputs["actual"][rows] > 0
        data["actual"] = dict(hit=int(actual.sum()))
        for k in MODES:
            pairs[k+"_vs_actual"] = change(wins[k], actual)
    return data


def shift(inputs, modes, reserved, dist):
    """Move the reserved block one step away from the target, keeping all else fixed."""
    c, g, b = inputs["starts"].astype(int).T
    rep = inputs["rep"]
    lookup = {(x, y, z, r): i for i, (x, y, z, r) in enumerate(zip(c, g, b, rep, strict=True))}
    require(len(lookup) == len(c), "Duplicate trial")
    left = np.flatnonzero(reserved & (dist >= 3))
    right = np.asarray([lookup[c[i], g[i], 2*b[i]-g[i], rep[i]] for i in left], dtype=int)
    require((inputs["seen"][left] == 0).all() and (inputs["seen"][right] > 0).all(),
            "Unexpected layout exposure")
    for key in ("donor", "origin", "lights"):
        np.testing.assert_array_equal(inputs[key][left], inputs[key][right])
    return dict(layouts=len(left)//REPS, n=len(left), modes={
        m: change(v["hit"][right], v["hit"][left]) for m, v in modes.items()})


def rounding(inputs, off, classic, reserved):
    rows = np.flatnonzero(reserved & (inputs["rep"] == 0))
    idx = inputs["test"][rows]
    require(len(set(idx)) == len(idx) and (idx >= 72).all() and (idx < 216).all(),
            "Not a reserved detour test")
    np.testing.assert_array_equal(inputs["starts"][rows], classic["starts"][idx])
    result = change(off["hit"][rows], classic["hit"][idx] > 0)
    result["changed_opening"] = int((off["opening"][rows] != classic["actions"][idx, 0]).sum())
    result["changed_path"] = int((off["actions"][rows] != classic["actions"][idx]).any(1).sum())
    return result


def subsets(inputs, grid):
    c, g, b = inputs["starts"].astype(int).T
    reserved = inputs["reserved"]
    adjacent = distance(b, g) == 1
    require((~reserved | adjacent).all() and np.array_equal(inputs["seen"] == 0, reserved),
            "Unexpected reserved or unseen board")
    masks = dict(all=np.ones(len(c), bool), adjacent=adjacent & ~reserved, far=~adjacent)
    if grid:
        masks.update(reserved=reserved, eligible=~reserved)
        for rep in range(REPS):
            masks[f"reserved_rep{rep}"] = reserved & (inputs["rep"] == rep)
        dist = distance(c, g)
        for k in ("reserved", "adjacent"):
            for d in range(2, 6):
                masks[f"{k}_d{d}"] = masks[k] & (dist == d)
    else:
        require(not reserved.any(), "Live reserved layout")
        masks.update(fresh=inputs["fresh"], post_click=~inputs["fresh"],
                     late=inputs["origin"] >= TICK-100000)
    return masks


def score_set(folder, grid, classic, reference):
    with np.load(folder/"inputs.npz", allow_pickle=False) as src:
        inputs = {k: src[k] for k in src.files if k != "past"}
    starts = inputs["starts"]
    axial = forced(starts)
    require((axial[0] ^ axial[1]).all(), "Expected only straight-line obstructions")
    modes = {}
    for name in MODES:
        with np.load(folder/f"{name}.npz", allow_pickle=False) as data:
            modes[name] = events(starts, data, name.endswith("_on"))
            if grid and name == "reset_off":
                actions = data["actions"]
    masks = subsets(inputs, grid)
    groups, shifts, rounded = {}, {}, {}
    c, g, _ = starts.astype(int).T
    for axis, selected in zip(AXES, axial, strict=True):
        counts = groups[axis] = {k: group(inputs, modes, selected & mask) for k, mask in masks.items()}
        for heading, direction in zip(("LR" if axis == "horizontal" else "UD"), (c > g, c < g), strict=True):
            counts[heading] = group(inputs, modes, selected & direction)
            if grid:
                counts["reserved_"+heading] = group(inputs, modes, selected & direction & masks["reserved"])
        if grid:
            expected = {"all": 240, "eligible": 168, "reserved": 72, "adjacent": 48, "far": 120}
            require(all(counts[k]["layouts"] == n and counts[k]["n"] == n*REPS
                        for k, n in expected.items()), "Incomplete grid")
            reserved = selected & masks["reserved"]
            shifts[axis] = shift(inputs, modes, reserved, distance(c, g))
            rounded[axis] = rounding(inputs, dict(modes["reset_off"], actions=actions), classic, reserved)
        else:
            baseline = reference[axis]
            require(counts["all"]["n"] == baseline["attempts"] and
                    counts["all"]["actual"]["hit"] == baseline["hits"] and
                    counts["all"]["layouts"] == 168, "Different historical attempts")
    return groups, shifts, rounded


def run(out, parent):
    files = manifest(parent, PARENT)
    recorded = json.loads(verified(parent, files, "live-routes.json").read_text())
    arms = {}
    for arm in ARMS:
        folder = out/arm
        path = verified(parent, files, f"arms/{arm}/forecasts/block_{TICK}.npz")
        with (np.load(path, allow_pickle=False) as archived,
              np.load(folder/"classic.npz", allow_pickle=False) as classic):
            for k in ("starts", "hit", "actions"):
                np.testing.assert_array_equal(classic[k], archived[k], strict=True)
            result = arms[arm] = {}
            for key in SETS:
                groups, shifts, rounded = score_set(folder/key, key == "grid", classic, recorded[arm])
                result[key] = groups
                if key == "grid":
                    result.update(shift=shifts, rounding=rounded)
                for axis in AXES:
                    row = groups[axis]["reserved" if key == "grid" else "all"]
                    print(arm, key, axis, row["n"], "hits", *(row["modes"][m]["hit"] for m in MODES),
                          flush=True)
    archive(out/"summary.json", dict(number=433, arms=arms), False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "parent"):
        parser.add_argument("--"+key, type=Path, required=True)
    run(**vars(parser.parse_args()))
