"""Task 00434. Recount live self-play and both frozen feedback modes from predicted squares."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import cursor_check as cursor
from cursor_check import array, require
from deepgrowth_scores import identical
from folio_eval import archive
from movecheck import SOURCE
from ratecontrol_check import manifest, verified
import square_check as standard

TICKS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 500, 2000, 6000, 10000, 25000, 50000, 75000, 100000)
COMMANDS = "UDLRC?"
CODES = np.frombuffer(COMMANDS.encode(), "S1")
LEFT = range(8, 49, 10)


def decode(patches):
    """No quantization before the decision. Sum all 256 values in float64."""
    array(patches, (*patches.shape[:-4], 4, 5, 8, 8), np.float32, "raw squares")
    require(0 <= patches.min() and patches.max() <= 1, "Invalid raw levels")
    sums = patches.sum(axis=(-4, -2, -1), dtype=np.float64)
    unique = (sums == sums.max(axis=-1, keepdims=True)).sum(-1) == 1
    return CODES[np.where(unique, sums.argmax(-1), 5)]


def raw_paths(starts, patches, images):
    """Simulate fixed trials, retaining float32 command pixels in each new observation."""
    n = len(starts)
    array(patches, (n, 24, 4, 5, 8, 8), np.float32, "frozen patches")
    actions = np.zeros((n, 24), "S1")
    boards = np.full((n, 25, 2), -1, np.int16)
    boards[:, 0] = starts[:, :2]
    hit = np.zeros((n, 2), np.int16)
    c, t, second = starts.T
    history = np.repeat(images[c, t, None].astype(np.float32), 24, axis=1)
    digest = hashlib.sha256()
    choices = decode(patches)
    active = np.arange(n)
    for i in range(24):
        digest.update(history)
        a = actions[active, i] = choices[active, i]
        current, target = boards[active, i].T
        new = cursor.move(current, a)
        clicked = (current == target) & (a == b"C")
        first = clicked & (hit[active, 0] == 0)
        hit[active[first], 0] = i+1
        hit[active[clicked & ~first], 1] = i+1
        goal = np.where(first & (second[active] >= 0), second[active], target)
        boards[active, i+1, 0] = new
        boards[active, i+1, 1] = goal
        keep = ((second[active] >= 0) & (hit[active, 1] == 0) & (i+1 < hit[active, 0]+12))
        active = active[keep]
        if not len(active):
            break
        past = history
        history = np.empty((len(active), 24, 64, 64), np.float32)
        history[:, :16] = past[keep, 8:]
        del past
        history[:, 16:20] = images[current[keep], target[keep], None]
        for j, x in enumerate(LEFT):
            history[:, 16:20, 4:12, x:x+8] = patches[active, i, :, j]*np.float32(255)
        history[:, 20:] = images[new[keep], goal[keep], None]
    require(not len(active), "Incomplete fixed trial")
    return dict(actions=actions, boards=boards, hit=hit, history_sha256=np.array(digest.hexdigest()))


def raw_scores(data, starts, images):
    result = raw_paths(starts, data["squares"], images)
    require(set(data) == {*result, "starts", "squares", "examples", "forecasts"}, "Raw fields")
    for key, value in dict(result, starts=starts).items():
        np.testing.assert_array_equal(data[key], value, strict=True, err_msg=key)
    actions, boards, hit = (result[k] for k in ("actions", "boards", "hit"))
    ids = np.array([0, 1, 180, 181], np.int16)
    np.testing.assert_array_equal(data["examples"], ids, strict=True)
    sample = array(data["forecasts"], (4, 24, 8, 64, 64), np.uint8, "display frames")
    crop = np.stack([sample[:, :, :4, 4:12, x:x+8] for x in LEFT], axis=3)
    display = np.rint(data["squares"][ids]*np.float32(255)).astype(np.uint8)
    unused = actions == b""
    require(np.array_equal(display, crop) and not sample[unused[ids]].any() and
            not data["squares"][unused].any(), "Wrong raw display or padding")
    scores = {}
    for group, sl in (("held", slice(180)), ("seen", slice(180, 360))):
        scores[group] = cursor.score(starts[sl], actions[sl], boards[sl], hit[sl])
    scores["click"] = dict(n=36, hit=int((hit[360:, 0] == 1).sum()),
                           unreadable=int((actions[360:, 0] == b"?").sum()))
    return scores


def all_moves(boards, actions, held):
    """Include both legs and every issued command up to and including each deadline."""
    active = actions[:180] != b""
    pairs = boards[:180, :-1][active]
    require(len(pairs) == held["moves"] and (pairs >= 0).all(), "Invalid move denominator")
    return int((actions[:180][active] == cursor.teacher(*pairs.T)).sum())


def thresholds(scores, ticks):
    """All crossings in sampled order. Use integer comparisons even for changing denominators."""
    tests, sustained = {}, {}
    for name, key, total in (("first", "hit", "n"), ("moves", "correct_moves", "moves")):
        counts = {t: (scores[str(t)]["held"][key], scores[str(t)]["held"][total]) for t in ticks}
        tests[name] = {}
        for pct in (100, 95, 80):
            down, up = [], []
            passing = True
            for t, (hits, n) in counts.items():
                ok = 100*hits >= pct*n
                if passing != ok:
                    (up if ok else down).append(t)
                passing = ok
            tests[name][str(pct)] = dict(below=down, recovered=up)
        x, y = counts[0]
        sustained[name] = (all(20*(x*n-h*y) >= n*y for h, n in
                               (counts[75000], counts[100000])) if ticks[-1] == 100000 else None)
    sustained["either"] = any(sustained.values()) if ticks[-1] == 100000 else None
    return dict(scores=scores, thresholds=tests, sustained=sustained)


def validate_live(data, legal, n):
    """Repeat the start and spawn draws in order. No teacher is needed for this check."""
    require(set(data) == {"before", "after", "squares", "actions", "reset"}, "Wrong stream fields")
    patches = array(data["squares"], (n, 4, 5, 8, 8), np.float32, "live patches")
    commands = decode(patches)
    np.testing.assert_array_equal(data["actions"], commands, strict=True)
    reset = array(data["reset"], (n,), bool, "live resets")
    before, after = (array(data[k], (n, 2), np.uint8, k).astype(np.int16) for k in ("before", "after"))
    moved = cursor.move(before[:, 0], commands)
    hits = (before[:, 0] == before[:, 1]) & (commands == b"C")
    timeout, second = np.zeros((2, n), bool)
    rng = np.random.default_rng(43401)
    choices = [legal[legal[:, 0] == i, 1] for i in range(36)]
    fresh, previous = True, None
    for i in range(n):
        require(fresh == reset[i], f"Bad reset at {i+1}")
        if fresh:
            previous = legal[rng.integers(len(legal))]
            pool = choices[previous[1]]
            next_target = pool[rng.integers(len(pool))]
            pool = choices[next_target]
            last_target = pool[rng.integers(len(pool))]
            deadline, leg = i+12, False
        c, t = previous
        require(before[i, 0] == c and before[i, 1] == t, f"Bad start at {i+1}")
        second[i] = leg
        timeout[i] = i+1 == deadline and not hits[i]
        fresh = timeout[i] or (hits[i] and leg)
        if hits[i]:
            t = last_target if leg else next_target
            deadline, leg = i+13, True
        previous = moved[i], t
        require(after[i, 0] == moved[i] and after[i, 1] == t, f"Bad outcome at {i+1}")
    return before, after, commands, hits, timeout, second


def live_summary(data, held, legal, ticks=TICKS):
    """Count each finished goal and episode at its last decision. Exclude unfinished attempts."""
    n = ticks[-1]
    before, after, actions, hits, timeout, second = validate_live(data, legal, n)
    correct = actions == cursor.teacher(*before.T)
    stalled = (before == after).all(1)
    repeat = np.zeros(n, bool)
    repeat[1:] = (~data["reset"][1:] & ~correct[1:] & ~correct[:-1] & stalled[:-1]
                  & (actions[1:] == actions[:-1]))
    goals = timeout | hits
    both = second & hits
    episodes = both | timeout
    reserved = np.zeros((36, 36), bool)
    reserved[tuple(held[:, :2].T)] = True
    seen, result = reserved[tuple(before.T)], reserved[tuple(after.T)]
    require(not seen[data["reset"]].any() and not result[hits].any(), "Reserved initial goal")

    def first(mask):
        return int(mask.argmax())+1 if mask.any() else None

    def pairs(positions, flags):
        return set(map(tuple, positions[flags]))

    def interval(lo, hi):
        def count(flag):
            return int(flag[lo:hi].sum())

        counts = {c: int((actions[lo:hi] == c.encode()).sum()) for c in COMMANDS}
        return dict(start=lo+1, end=hi, moves=hi-lo, correct_moves=count(correct),
                    goals=count(goals), hits=count(hits), timeouts=count(timeout),
                    first_goals=count(goals & ~second), first_hits=count(hits & ~second),
                    second_goals=count(goals & second), second_hits=count(both),
                    episodes=count(episodes), both=count(both), incorrect_repeats=count(repeat),
                    stalled=count(stalled), held_before=count(seen), held_after=count(result),
                    commands=counts)

    pre, post = pairs(before, seen), pairs(after, result)
    failed = first(timeout)
    return dict(first_error=first(~correct), first_timeout=failed,
                first_timeout_start=None if failed is None else failed-11,
                first_held_before=first(seen), first_held_after=first(result),
                totals=interval(0, n), intervals=[interval(a, b) for a, b in zip(ticks, ticks[1:])],
                distinct_boards=len(pre | post), distinct_before=len(pre), distinct_after=len(post))


def run(out, parent, mode, partial=None):
    files = manifest(parent, SOURCE)
    starts, legal = cursor.trials()
    cursor.check_layouts(starts)
    images, lights = standard.render(), standard.lights()
    info = json.loads((out/"Live"/"info.json").read_text())
    require(info["number"] == 419 and info["mode"] == mode and info["parent"] == SOURCE
            and info["seed"] == 43401 and info["ticks"] == list(TICKS), "Wrong live run")
    ticks = [t for t in TICKS if partial is None or t <= partial]
    rows = {"Raw": {}, "Standard": {}}
    for t in ticks:
        for feedback, scores in rows.items():
            with np.load(out/feedback/"forecasts"/f"{t}.npz", allow_pickle=False) as saved:
                data = dict(saved)
            if feedback == "Standard":
                if t == 0:
                    path = verified(parent, files, "Ordinary/forecasts/100000.npz")
                    with np.load(path, allow_pickle=False) as previous:
                        identical(dict(previous), data)
                row = standard.recount(data, starts, images, lights)
            else:
                row = raw_scores(data, starts, images)
            held = row["held"]
            held["correct_moves"] = all_moves(data["boards"], data["actions"], held)
            scores[str(t)] = row
            if partial is None:
                print(feedback, t, "verified first, both, correct moves, moves", held["hit"],
                      held["second"], held["correct_moves"], held["moves"], flush=True)
    result = dict(number=419, mode=mode, ticks=ticks,
                  arms={k: thresholds(v, ticks) for k, v in rows.items()})
    if partial is not None:
        print(json.dumps(result, allow_nan=False))
    else:
        with np.load(out/"Live"/"stream.npz", allow_pickle=False) as live:
            result["live"] = live_summary(dict(live), starts[:180], legal)
        archive(out/"summary.json", result, False)
        print(mode, "verified live counts", result["live"]["totals"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--mode", choices=("Raw", "Lit"), required=True)
    parser.add_argument("--partial", type=int, choices=TICKS,
                        help="Print JSON for frozen tests through the specified tick, without the live stream.")
    run(**vars(parser.parse_args()))
