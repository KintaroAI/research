"""Task 00449. Separate exploration at inference from learning that survives greedy testing."""
import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

import cursorblock_check as block
from cursorblock_scores import events
from cursorboost_scores import AXIAL
from cursor_check import array, check_layouts, distance, move, require, trials
from cursorcold_scores import checkpoint
from cursorfork import ARMS as STUDENTS, LIMIT, REPS
from cursorfork_scores import AXES, change, first, winner
from cursorsoft import AGE, ARMS, END, PARENT, SEED, TAPES, TEMP, TICKS, reference
from cursorstretch_routes import forced
from folio_eval import archive
from ratecontrol_check import manifest, verified
from selfplay_scores import COMMANDS
import square_check

MODES = ("carry_off", "carry_on")
LIVE_KEYS = ("before", "after", "actions", "proposed", "reset", "familiarity", "repeated")


def differences(proposed, greedy, actions):
    """Separate changes due to visits, sampling, and their net effect."""
    adjusted = proposed != greedy
    sampled = greedy != actions
    changed = proposed != actions
    return dict(adjusted=adjusted, sampled=sampled, changed=changed,
                restored=sampled & ~changed, third_choice=sampled & adjusted & changed)


def check_policy(scores, visits, data, active, sample):
    """Reapply the command policy on the recorded path. Never score the padding."""
    proposed, played = (data[k][active] for k in ("proposed", "actions"))
    greedy = data["greedy"][active] if sample else played
    np.testing.assert_array_equal(winner(scores), proposed)
    adjusted = scores - .18*visits
    np.testing.assert_array_equal(winner(adjusted), greedy)
    if sample:
        weights = np.exp((adjusted-adjusted.max(1, keepdims=True))/TEMP)
        bounds = (weights/weights.sum(1, keepdims=True)).cumsum(1)
        draws = np.random.default_rng(SEED).random(active.shape)
        np.testing.assert_array_equal(data["uniform"], draws, strict=True)
        index = (bounds[:, :-1] <= draws[active, None]).sum(1)
        np.testing.assert_array_equal(np.array(list("UDLRC"), "S1")[index], played)


def grid_trials(starts, data, visits, tapes):
    n = len(starts)
    boards = array(data["boards"], (n, LIMIT+1, 3), np.int16, "grid boards")
    actions, proposed = (array(data[k], (n, LIMIT), "S1", k) for k in ("actions", "proposed"))
    hit = array(data["hit"], (n,), np.int16, "grid result")
    active = actions != b""
    require(np.array_equal(starts, boards[:, 0]) and
            np.array_equal(active, np.arange(LIMIT) < np.where(hit, hit, LIMIT)[:, None]),
            "Wrong grid order or padding")
    scores, levels = (array(data[k], (n, LIMIT, 5), np.float64, k)[active]
                      for k in ("brightness", "familiarity"))
    sample = tapes > 1
    check_policy(scores, levels if visits else 0, data, active, sample)
    c, g, b = boards[:, :-1].transpose(2, 0, 1)
    dest = move(c, actions)
    collided = (dest == b) & active
    require(np.array_equal(first((actions == b"C") & (c == g)), hit)
            and np.array_equal(boards[:, :-1, 1:][active], boards[:, 1:, 1:][active])
            and np.array_equal(np.where(collided, c, dest)[active], boards[:, 1:, 0][active]),
            "Incorrect grid outcome")
    greedy = data["greedy"] if sample else actions
    diff = {k: (v & active).sum(1) for k, v in differences(proposed, greedy, actions).items()}
    return dict(hit=hit > 0, moves=active.sum(1), sampled_trials=diff["sampled"] > 0,
                collided=collided.any(1), recovered=collided.any(1) & (hit > 0),
                wrong_click=((actions == b"C") & (c != g)).sum(1), **diff)


def groups(starts, reserved):
    h, v = forced(starts)
    require((h ^ v).all(), "Non-detour in grid")
    _, g, b = starts.astype(int).T
    adjacent = distance(g, b) == 1
    return {axis: dict(all=mask, reserved=mask & reserved, eligible=mask & ~reserved,
                       adjacent=mask & ~reserved & adjacent, far=mask & ~adjacent)
            for axis, mask in zip(AXES, (h, v), strict=True)}


def compare_grid(data, before, masks, tapes):
    """Tile the prior outcomes once per tape, preserving the order within each tape."""
    def row(mode, mask):
        ref, trial = before[mode], data[mode]
        selected = np.tile(mask, tapes)
        result = {k: int(v[selected].sum()) for k, v in trial.items()}
        wins = trial["hit"][selected].reshape(tapes, -1)
        result.update(change(wins.ravel(), np.tile(ref["hit"][mask], tapes)))
        result["by_tape"] = wins.sum(1).tolist()
        result["layouts"] = int(mask.sum())//REPS
        result["inputs_any"] = int(wins.any(0).sum())
        result["inputs_all"] = int(wins.all(0).sum())
        return result

    return {axis: {key: {m: row(m, mask) for m in MODES} for key, mask in values.items()}
            for axis, values in masks.items()}


def previous(fork, name):
    with np.load(reference(fork, f"{name}/grid/inputs.npz"), allow_pickle=False) as src:
        starts, reserved = src["starts"], src["reserved"]
    result = {}
    for mode in MODES:
        path = reference(fork, f"{name}/grid/{mode}.npz")
        with np.load(path, allow_pickle=False) as src:
            np.testing.assert_array_equal(src["boards"][:, 0], starts)
            result[mode] = dict(hit=src["hit"] > 0)
    return starts, groups(starts, reserved), result


def grid(folder, starts, tapes):
    result = {}
    for mode in MODES:
        with np.load(folder/f"{mode}.npz", allow_pickle=False) as src:
            result[mode] = grid_trials(np.tile(starts, (tapes, 1)), dict(src), mode == "carry_on", tapes)
    return result


def pilot(out, fork):
    table = {}
    for name in STUDENTS:
        starts, masks, prior = previous(fork, name)
        results = grid(out/"pilot"/name, starts, TAPES)
        table[name] = compare_grid(results, prior, masks, TAPES)
        for axis in AXES:
            for mode in MODES:
                r = table[name][axis]["reserved"][mode]
                print("Pilot", name, axis, mode, "reserved", r["before"], "->", r["hit"],
                      "of", r["n"], "sampled changes", r["sampled"], "of", r["moves"], flush=True)
    archive(out/"pilot.json", dict(number=434, pilot=table), False)
    return table


def routes(data, flags, offset):
    """Group resolved attempts by their initial geometry, including the unfinished parent attempt."""
    ends = np.flatnonzero(flags["goals"])
    starts = np.flatnonzero(flags["starts"])[:len(ends)]
    starts, ends = starts[ends >= offset], ends[ends >= offset]
    layouts = data["before"][starts].astype(int)
    _, goals, blocks = layouts.T
    close = distance(goals, blocks) == 1
    wins = flags["hits"][ends]
    helped = {}
    for k in ("adjusted", "sampled", "changed"):
        counts = np.r_[0, np.cumsum(flags[k])]
        helped[k] = counts[ends+1] > counts[starts]

    def row(mask):
        result = dict(n=int(mask.sum()), hit=int(wins[mask].sum()),
                      layouts=len(np.unique(layouts[mask], axis=0)))
        for k, events in helped.items():
            result[k] = int(events[mask].sum())
            result[k+"_hits"] = int((wins & events & mask).sum())
        return result

    return {axis: dict(all=row(mask), adjacent=row(mask & close), far=row(mask & ~close))
            for axis, mask in zip(AXES, forced(layouts), strict=True)}


def live(prefix, stream, step=10000):
    offset = len(prefix["actions"])
    n = len(stream["actions"])
    data = {k: np.concatenate([prefix[k], stream[k]]) for k in LIVE_KEYS}
    data["greedy"] = np.concatenate([prefix["actions"], stream["greedy"]])
    flags = events(data)
    flags.update(differences(data["proposed"], data["greedy"], data["actions"]))
    require(np.array_equal(flags["overrides"], flags["changed"]), "Override totals differ")
    after = flags["after_collision"]
    last = np.roll(data["actions"], 1)
    for k in ("actions", "proposed", "greedy"):
        flags[k+"_repeat_after"] = after & (data[k] == last)
    flags["sampled_after"] = after & flags["sampled"]

    def row(lo, hi):
        sl = slice(offset+lo, offset+hi)
        result = {k: int(v[sl].sum()) for k, v in flags.items()}
        goals, hits = result["goals"], result["hits"]
        for field, key in (("commands", "actions"), ("proposals", "proposed"), ("greedy_commands", "greedy")):
            result[field] = {c: int((data[key][sl] == c.encode()).sum()) for c in COMMANDS}
            require(sum(result[field].values()) == hi-lo, "Unknown action")
        result.update(start=lo+1, end=hi, moves=hi-lo, hit_rate=hits/goals if goals else None,
                      board_mse=float(stream["errors"][lo:hi, 2].mean(dtype=np.float64)))
        return result

    starts = np.flatnonzero(flags["starts"])
    carried = offset-int(starts[starts <= offset][-1])
    unfinished = len(data["actions"])-int(starts[-1]) if not flags["goals"][-1] else 0
    all_rows = row(0, n)
    require(all_rows["starts"]+bool(carried)-bool(unfinished) == all_rows["goals"],
            "Broken attempt carry")
    return dict(all=all_rows, intervals=[row(i, min(i+step, n)) for i in range(0, n, step)],
                routes=routes(data, flags, offset), carried_turns=carried, unfinished_turns=unfinished)


def continuation(folder, prefix):
    sample = folder.name == "Mild"
    with np.load(folder/"stream.npz", allow_pickle=False) as f:
        stream = {k: f[k] for k in (*LIVE_KEYS, "greedy", "uniform", "temperature", "errors")}
        squares = array(f["squares"], (END, 4, 5, 8, 8), np.float32, "live squares")
        scores = squares.mean((1, 3, 4), dtype=np.float64)
    np.testing.assert_array_equal(stream["temperature"], np.full(END, TEMP if sample else 0.), strict=True)
    np.testing.assert_array_equal(stream["uniform"], np.random.default_rng(SEED).random(END), strict=True)
    if not sample:
        np.testing.assert_array_equal(stream["actions"], stream["greedy"])
    check_policy(scores, stream["familiarity"], stream, np.ones(END, bool), sample)
    row = live(prefix, stream)
    print(folder.name, "live", row["all"]["hits"], "of", row["all"]["goals"],
          "sampled changes", row["all"]["sampled"], flush=True)
    return row, dict(stream, scores=scores)


def divergence(a, b):
    def different(x, y):
        changed = np.flatnonzero((x != y).reshape(len(x), -1).any(1))
        return int(changed[0])+1 if len(changed) else None

    row = {k: different(a[k], b[k]) for k in ("before", "after", "scores", "proposed", "greedy", "actions")}
    require(row["actions"] == different(b["greedy"], b["actions"]),
            "Divergence before first sampled change")
    stop = row["actions"] or len(a["actions"])
    for k in ("before", "scores", "proposed", "greedy", "familiarity"):
        np.testing.assert_array_equal(a[k][:stop], b[k][:stop])
    return row


def standard(folder, fixtures, source, baseline):
    rows, wins = {}, {}
    for tick in TICKS:
        row, cases, _ = checkpoint(folder, tick, fixtures, (source, AGE) if not tick else None)
        if not tick:
            require(row == baseline, "Starting tests do not match vm-00432")
        with np.load(folder/f"forecasts/block_{tick}.npz", allow_pickle=False) as f:
            h, v = forced(f["starts"][AXIAL])
        for axis, mask in zip(AXES, (h, v), strict=True):
            headings = "LR" if axis == "horizontal" else "UD"
            cases[axis] = cases["axial"][mask]
            count = int(cases[axis].sum())
            require(len(cases[axis]) == 72 and count == sum(row["directions"][k] for k in headings),
                    "Wrong directional counts")
            row["directions"][axis] = count
        rows[str(tick)], wins[str(tick)] = row, cases
        print(folder.name, tick, "empty", row["held"]["second"], "obstacles", row["block"]["hit"],
              "pairs", row["paired"]["three"], "directions", row["directions"], flush=True)
    return rows, wins


def decision(arms):
    a, b = (arms[name] for name in ARMS)
    late = {}
    for tick in map(str, TICKS[-2:]):
        x, y = a["scores"][tick], b["scores"][tick]
        dh, dv = (y["directions"][k]-x["directions"][k] for k in AXES)
        de = y["held"]["second"]-x["held"]["second"]
        late[tick] = dict(vertical=dv, horizontal=dh, empty=de, passes=dv >= 12 and dh >= -6 and de >= -9)

    def compare(x, y):
        diff = Fraction(y["hits"], y["goals"])-Fraction(x["hits"], x["goals"])
        return dict(pp=float(100*diff), drop_five=diff <= Fraction(-1, 20))

    return dict(late=late, passes=all(r["passes"] for r in late.values()),
                live=compare(a["live"]["all"], b["live"]["all"]),
                final_10k=compare(a["live"]["intervals"][-1], b["live"]["intervals"][-1]))


def run(out, parent, fork, pilot_only=False):
    files = manifest(parent, PARENT)
    results = dict(number=434, pilot=pilot(out, fork))
    if pilot_only:
        return
    baseline = json.loads(verified(parent, files, "summary.json").read_text())["arms"]["Ramp"]
    with np.load(verified(parent, files, "arms/Ramp/stream.npz"), allow_pickle=False) as f:
        reset = array(f["reset"], (AGE,), bool, "parent resets")
        # Keep enough of the recording to reconstruct the current attempt and collision responses.
        begin = np.flatnonzero(reset)[-1]
        prefix = {k: f[k][begin:].copy() for k in LIVE_KEYS}
    for key in ("", "block_"):
        verified(parent, files, f"arms/Ramp/forecasts/{key}{AGE}.npz")
    source = parent/"arms/Ramp/forecasts"
    boards, _ = trials()
    check_layouts(boards)
    fixtures = boards, square_check.render(), square_check.lights(), block.lights()
    starts, masks, prior = previous(fork, "Ramp")
    arms, streams, wins, grids = {}, {}, {}, {}
    for name in ARMS:
        folder = out/"arms"/name
        real, streams[name] = continuation(folder, prefix)
        scores, wins[name] = standard(folder, fixtures, source, baseline["scores"][str(AGE)])
        grids[name] = grid(folder/"grid", starts, 1)
        arms[name] = dict(live=real, scores=scores, grid=compare_grid(grids[name], prior, masks, 1))

    def compare(later, before):
        return {t: {k: change(v, (later["0"] if before is None else before[t])[k])
                    for k, v in cases.items()} for t, cases in later.items()}

    matched = {name+"_vs_start": compare(wins[name], None) for name in ARMS}
    matched["Mild_vs_Greedy"] = compare(wins["Mild"], wins["Greedy"])
    results.update(arms=arms, matched=matched, decision=decision(arms), divergence=divergence(*streams.values()),
                   grid_comparison=compare_grid(grids["Mild"], grids["Greedy"], masks, 1))
    archive(out/"summary.json", results, False)
    print("Decision", results["decision"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "parent", "fork"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--pilot-only", action="store_true")
    run(**vars(parser.parse_args()))
