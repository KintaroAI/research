"""Task 00437. Separate assisted play, anticipation before feedback, and unassisted recovery."""
import argparse
from pathlib import Path

import numpy as np

from cursor_check import move, require
from cursorblock_check import recount
from cursorblock_world import ARMS, END, TICKS
from folio_eval import archive
from movecheck import SOURCE
from ratecontrol_check import manifest
from selfplay_scores import COMMANDS


def on_route(boards):
    c, g, b = boards.astype(np.int16).T
    y, x = divmod(c, 6)
    r, s = divmod(g, 6)
    i, j = divmod(b, 6)
    return ((i == y) & ((x-j)*(s-j) <= 0)) | ((j == s) & ((y-i)*(r-i) <= 0))


def events(data):
    before, after = data["before"].astype(np.int16), data["after"].astype(np.int16)
    c, g, b = before.T
    n = len(before)
    for board in (before, after):
        _, target, block = board.T
        require(((target ^ 1) != block).all() and
                (((target//6 ^ 1)*6 + target % 6) != block).all(), "Reserved combination exposed")
    command = data["actions"]
    hit = (command == b"C") & (c == g)
    require(np.array_equal(hit, (after[:, 1] != g)) and np.array_equal(hit, after[:, 2] != b),
            "Unexpected target or obstacle change")
    start = data["reset"].copy()
    start[1:] |= hit[:-1]
    begins = np.flatnonzero(start)
    require(begins[0] == 0, "Missing initial board")
    turns = np.arange(n) - np.maximum.accumulate(np.where(start, np.arange(n), 0))+1
    timeout = (turns == 12) & ~hit
    require(turns.max() <= 12 and np.array_equal(timeout[:-1], data["reset"][1:]),
            "Inconsistent time limit")
    done = hit | timeout
    require(np.array_equal(done[:-1], start[1:]), "Wrong target boundaries")
    cursor_moved = after[:, 0] != c
    obstacle = move(c, command) == b
    wall = np.isin(command, np.array(list("UDLR"), "S1")) & ~cursor_moved & ~obstacle
    changed = data["proposed"] != command
    inside = ~start[1:]
    reversal = np.zeros(n, bool)
    reversal[1:] = inside & cursor_moved[1:] & cursor_moved[:-1] & (after[1:, 0] == c[:-1])
    # Attribute a response to the decision after a collision only when the target is unchanged.
    following = np.r_[False, inside & obstacle[:-1]]
    require(np.array_equal(following[1:], obstacle[:-1] & ~timeout[:-1]), "Broken collision boundary")
    response = following & (command != np.roll(command, 1))
    origins = np.maximum.accumulate(np.where(start, np.arange(n), 0))
    hard = on_route(before)[origins]
    bumped = np.logical_or.reduceat(obstacle, begins)
    intervention = np.logical_or.reduceat(changed, begins)
    ends = np.flatnonzero(done)
    any_hit = np.zeros(n, bool)
    any_help = np.zeros(n, bool)
    any_hit[ends] = bumped[:len(ends)]
    any_help[ends] = intervention[:len(ends)]
    return dict(goals=done, hits=hit, timeouts=timeout, starts=start, on_route=hard & done,
                on_route_hits=hard & hit, collisions=obstacle, collided=done & any_hit,
                recovered=hit & any_hit, collision_free=hit & ~any_hit, wall=wall,
                after_collision=following, change_after=response, move_after=following & cursor_moved,
                reached=cursor_moved & (after[:, 0] == g), wrong_click=(command == b"C") & ~hit,
                familiar=(data["familiarity"] > 0).any(1), overrides=changed,
                assisted=done & any_help, assisted_hits=hit & any_help,
                cursor_moved=cursor_moved, stalled=~(cursor_moved | hit), reversals=reversal,
                novel=~data["repeated"])


def live(folder):
    with np.load(folder/"stream.npz", allow_pickle=False) as stream:
        data = {k: stream[k] for k in ("before", "after", "actions", "proposed", "reset", "familiarity",
                                       "repeated", "errors")}
    flags = events(data)
    require(len(data["actions"]) == END, "Incomplete life")

    def row(lo, hi):
        sl = slice(lo, hi)
        def counts(k):
            return {cmd: int((data[k][sl] == cmd.encode()).sum()) for cmd in COMMANDS}
        return dict(start=lo+1, end=hi, moves=hi-lo, board_mse=float(data["errors"][sl, 2].mean(dtype=np.float64)),
                    commands=counts("actions"), proposals=counts("proposed"),
                    **{name: int(values[sl].sum()) for name, values in flags.items()})

    first = np.flatnonzero(flags["overrides"])
    return dict(all=row(0, END), intervals=[row(t-10000, t) for t in range(10000, END+1, 10000)],
                first_override=int(first[0])+1 if len(first) else None)


def diagnostic(folder, t):
    """Inspect first moves without post-action conditioning or unearned credit for standing still."""
    with np.load(folder/"forecasts"/f"block_{t}.npz", allow_pickle=False) as data:
        starts, first = data["starts"], data["actions"][:, 0]
        actions, boards = data["actions"], data["boards"]
    with np.load(folder/"forecasts"/f"{t}.npz", allow_pickle=False) as ref:
        empty = dict(zip(map(tuple, ref["starts"][:360, :2]), ref["actions"][:360, 0], strict=True))
    matched = [(tuple(start[:2]), cmd) for start, cmd in zip(starts, first, strict=True)
               if tuple(start[:2]) in empty]
    comparison = dict(n=len(matched), unique=len({k for k, _ in matched}),
                      changed=sum(int(empty[k] != cmd) for k, cmd in matched),
                      click_without=sum(int(empty[k] == b"C") for k, _ in matched),
                      click_with=sum(int(cmd == b"C") for _, cmd in matched))
    c, g, b = starts.T
    intended = move(c, first)
    free = (intended != c) & (intended != b)
    got_there = (boards[:, :, 0] == g[:, None]).any(1)
    pressed = (actions == b"C") & (boards[:, :-1, 0] != g[:, None])
    return dict(matched=comparison, clicks=int((actions == b"C").sum()),
                commands={k: int((first == k.encode()).sum()) for k in COMMANDS},
                first_blocked=int((intended == b).sum()), first_moved=int(free.sum()),
                reached=int(got_there.sum()), premature=int(pressed.any(axis=1).sum()),
                switch=int((actions[:72:2, 0] != actions[1:72:2, 0]).sum()))


def decide(arms):
    a, b = (arms[name]["scores"] for name in ARMS)
    late = ("75000", "100000")
    baseline = a["0"]["paired"]["three"]
    require(a["0"] == b["0"], "Unequal baseline evaluations")
    verdict = {}
    for arm, scores in zip(ARMS, (a, b), strict=True):
        anticipates = all(scores[t]["paired"]["three"] >= max(18, baseline+9) for t in late)
        retained = all(scores[t]["held"]["second"] >= 144 for t in late)
        verdict[arm] = dict(anticipates=anticipates, retained=retained, both=anticipates and retained)
    gains = [b[t]["paired"]["three"]-a[t]["paired"]["three"] for t in late]
    return dict(arms=verdict, baseline=baseline, late_gains=gains, explorer_margin=min(gains) >= 4)


def run(out, parent):
    files = manifest(parent, SOURCE)
    arms = {}
    for arm in ARMS:
        folder = out/"arms"/arm
        play = live(folder)
        require(arm != "Ordinary" or play["all"]["overrides"] == 0, "Control was assisted")
        rows = {}
        for t in TICKS:
            row = recount(folder, t, parent, files)
            row["diagnostic"] = diagnostic(folder, t)
            require(row["paired"]["different"] == row["diagnostic"]["switch"], "Wrong paired rows")
            rows[str(t)] = row
            print(arm, t, "unassisted paired first and three", row["paired"]["first"],
                  row["paired"]["three"], "obstacle clicks", row["block"]["hit"],
                  "empty pairs", row["held"]["second"], flush=True)
        arms[arm] = dict(live=play, scores=rows)
    result = dict(number=422, arms=arms, decision=decide(arms))
    archive(out/"summary.json", result, False)
    print("Verified", result["decision"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent"):
        p.add_argument("--"+flag, type=Path, required=True)
    run(**vars(p.parse_args()))
