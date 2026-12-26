"""Task 00469. Replay the legal walks, imagined histories and outcome scores on CPU."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from cursor_check import array, require
import eight_verify as check
import mazecursor_verify as game
from pairedbase import initial
import paired_verify as prior
from ratecontrol_check import exact


TICKS = (500000, 1000000)
MODES = ("walk", "wall", "free")
HORIZONS = (4, 8, 16, 32)


def minimum_shifts(starts):
    """Find the best achievable schedule along a walk of 24 actual displacements.

    Before wall attempt k the cursor has made 3k legal moves, or 3k±1 when
    shifted. Each three-position interval is disjoint from the next, so we
    can keep just the lowest cost ending at each cell after every interval.
    The last opportunity is move 24, with no late option.
    """
    n = len(starts)
    cells = np.arange(36)[:, None]
    y = cells//6+game.ROWS[:4]
    x = cells % 6+game.COLS[:4]
    in_bounds = (0 <= x) & (x < 6) & (0 <= y) & (y < 6)
    neighbors = np.where(in_bounds, y*6+x, cells)
    walls = starts[:, 2, None, None] & game.BITS[neighbors] != 0
    touches = (walls & in_bounds).any(2)
    blocked = (starts[:, 2, None] & game.BITS) != 0
    legal = in_bounds & ~walls & ~blocked[:, :, None]
    infinity = 100

    def advance(cost):
        # Legal steps are reversible. Minimize over the traversable predecessors.
        return np.minimum.reduce(np.where(legal, cost[:, neighbors], infinity), axis=2)

    best = np.full((n, 36), infinity, dtype=np.int16)
    best[np.arange(n), starts[:, 0]] = 0
    best = advance(best)
    for k in range(1, 9):
        early = advance(best)
        on_time = advance(early)
        best = np.minimum(advance(np.where(touches, early+1, infinity)),
                          np.where(touches, on_time, infinity))
        if k < 8:
            late = advance(on_time)
            best = np.minimum(advance(best), np.where(touches, late+1, infinity))
    return best.min(1)


def scripts(data, d, lengths):
    starts = data["starts"]
    n = len(starts)
    ids = np.arange(n)
    for key in ("walk", "wall"):
        commands = array(data[key], (n, 32), np.int8, key)
        require(((0 <= commands) & (commands < 4)).all(), "Fixed scripts may not click")
        previous = current = starts
        contacts = np.zeros_like(commands, bool)
        for t, a in enumerate(commands.T):
            following, _, wall = game.step(current, a)
            moved = following[:, 0] != current[:, 0]
            if key == "walk":
                require(moved.all(), "Legal walk stalled")
                teacher = game.teacher(current, d, ids)
                exact(a[t < lengths], teacher[t < lengths], "shortest route")
                reverse = (following[:, 0] == previous[:, 0]) & (t >= lengths)
                if reverse.any():
                    for k in range(4):
                        other = game.step(current, np.full(n, k))[0][:, 0]
                        alternative = (other != current[:, 0]) & (other != previous[:, 0])
                        require(not (reverse & alternative).any(), "Avoidable reversal")
            else:
                require((moved | wall).all(), "Scheduled wall walk hit a boundary")
                contacts[:, t] = wall
            previous, current = current, following
    require((contacts.sum(1) == 8).all(), "Wrong number of wall attempts")
    times = np.column_stack([np.flatnonzero(x)+1 for x in contacts]).T
    offset = times-np.arange(4, 33, 4)
    require((np.abs(offset) <= 1).all(), "Wall attempt outside scheduled neighborhood")
    shifts = np.count_nonzero(offset, axis=1)
    require(np.array_equal(shifts, minimum_shifts(starts)), "Avoidable schedule changes")
    exact(data["shifted"], shifts > 0, "shifted schedule flags")
    return dict(shifted_starts=int((shifts > 0).sum()), early=int((offset < 0).sum()),
                late=int((offset > 0).sum()), on_time=int((offset == 0).sum()))


def outcomes(starts, commands, pixels):
    """Apply chosen actions to the simulator independently of every imagined board."""
    n, steps = commands.shape
    array(commands, (n, steps), np.int8, "actions")
    array(pixels, (n, steps, 64, 64), np.uint8, "results")
    fields = {name: np.zeros((n, steps), bool) for name in
              ("scored", "moved", "wall", "edge", "blocked", "missed")}
    hit = np.zeros(n, np.int16)
    after = np.full((n, steps, 3), -1, np.int64)
    current = starts.copy()
    for j, action in enumerate(commands.T):
        ids = np.flatnonzero(hit == 0)
        require((action[hit != 0] == -1).all(), "Action after successful click")
        a = action[ids]
        real, terminal, wall = game.step(current[ids], a)
        changed = real[:, 0] != current[ids, 0]
        fields["scored"][ids, j] = ~terminal
        fields["moved"][ids, j] = changed
        fields["wall"][ids, j] = wall
        fields["blocked"][ids, j] = (a != 4) & ~changed
        fields["edge"][ids, j] = (a != 4) & ~changed & ~wall
        fields["missed"][ids, j] = (a == 4) & ~terminal
        hit[ids[terminal]] = j+1
        after[ids, j] = current[ids] = real
    active = commands >= 0
    require(not pixels[~active].any(), "Predicted after terminal step")
    decoded = np.full_like(after, -1)
    decoded[active] = prior.read(pixels[active])
    scored = fields["scored"]
    right = scored & (decoded == after).all(2)
    echoed = scored & (prior.choose(pixels) == commands)
    failed = np.zeros(n, np.int16)
    for k in range(steps-1, -1, -1):
        failed[scored[:, k] & ~right[:, k]] = k+1
    return dict(**fields, exact=right, echoed=echoed, first_error=failed, decoded=decoded,
                hit=hit, after=after)


def history(data, rows, free, sample=None):
    """Rebuild full histories from archived raw imagery and lights. No simulator feedback."""
    actions = rows["actions"]
    n, steps = actions.shape
    film = np.empty((n, 24+2*steps, 64, 64), np.uint8)
    film[:, :24] = data["history"]
    digest = hashlib.sha256()
    for t in range(steps):
        ids = np.flatnonzero(actions[:, t] >= 0)
        if not len(ids):
            break
        chosen = ids[t % len(ids)]
        pos = 2*t+24
        # Command and result share the same clean strip. Keep the lower
        # 48 rows of the last board for the command, even on invalid reads.
        film[ids, pos:pos+2, :16] = 22
        for a in range(5):
            group = ids[actions[ids, t] == a]
            x = 8+10*a
            film[ids, pos:pos+2, 4:12, x:x+8] = 48
            film[group, pos:pos+2, 4:12, x:x+8] = data["lights"][group, t, None]
        film[ids, pos, 16:] = film[ids, pos-1, 16:]
        film[ids, pos+1, 16:] = rows["results"][ids, t, 16:]
        for j, key in ((0, "policy"), (1, "results")):
            if not free and j == 0:
                continue
            part = slice(2*t+j, pos+j)
            digest.update(np.ascontiguousarray(film[ids, part]))
            if sample is not None:
                sample(film[chosen:chosen+1, part], rows[key][chosen:chosen+1, t:t+1])
    return digest.hexdigest()


def counts(v):
    return int(np.count_nonzero(v))


def summary(starts, lengths, trace):
    """Recount at each depth. A terminal click cannot extend a perfect prefix."""
    hit = trace["hit"]
    first = trace["first_error"]
    correct = trace["exact"]
    scored = trace["scored"]
    t = np.arange(1, scored.shape[1]+1)
    eligible = (hit[:, None] == 0) | (hit[:, None] > t)
    exact(scored, eligible, "active prefix lengths")
    alive = (first[:, None] == 0) | (first[:, None] > t)
    prefix = alive & eligible
    failure = first[:, None] == t
    finish = hit[:, None] == t
    stalls = trace["missed"] | trace["blocked"]
    total = dict(decisions=counts(scored)+counts(hit), clicks=counts(hit),
                 clean_clicks=counts((hit > 0) & (first == 0)), shortest=counts(hit == lengths+1),
                 reached=counts((trace["after"][:, :, 0] == starts[:, 1:2]).any(1)),
                 scored=counts(scored), exact=counts(correct), echoed=counts(trace["echoed"]),
                 stalls=counts(stalls), runs_stalled=counts(stalls.any(1)),
                 complete=counts(hit == 0), complete_exact=counts((hit == 0) & (first == 0)))
    fields = dict(count=scored, exact=correct, prefix=prefix, echoed=trace["echoed"],
                  first_error=failure, clicks=finish)
    for key in ("moved", "wall", "edge", "missed", "blocked"):
        flag = trace[key]
        fields[key] = flag
        fields[key+"_exact"] = flag & correct
        total[key] = counts(flag)
        total[key+"_exact"] = counts(correct[flag])
        if key != "blocked":
            total["first_"+key] = counts(failure[flag])
    result = {k: f.sum(0).tolist() for k, f in fields.items()}
    horizon = {}
    for h in HORIZONS:
        if h > len(t):
            continue
        active = scored[:, h-1]
        ok = prefix[:, h-1]
        moved = trace["moved"][:, :h].sum(1)
        numbers = dict(eligible=counts(active), exact=counts(correct[:, h-1]), prefix=counts(ok),
                       finished=counts(~active), clean_finishes=counts(first[~active] == 0))
        for name, use in (("all_moved", moved == h), ("half_moved", moved >= h//2),
                          ("no_moves", moved == 0)):
            numbers[name] = counts(active[use])
            numbers[name+"_prefix"] = counts(ok[use])
        horizon[str(h)] = numbers
    return dict(**result, totals=total, horizon=horizon)


def paired(early, late):
    result = {}
    for name, a, b in (("exact", early, late), ("prefix", np.cumprod(early, axis=1),
                                                 np.cumprod(late, axis=1))):
        label = 2*a+b
        result[name] = {k: (label == i).sum(0).tolist()
                        for i, k in enumerate(("neither", "gained", "lost", "both"))}
    return result


def check_mode(data, mode, rows, lengths, digest, sample):
    starts = data["starts"]
    n = len(starts)
    commands = array(rows["actions"], (n, 32), np.int8, "commands")
    if mode == "free":
        policy = array(rows["policy"], (n, 32, 64, 64), np.uint8, "policy")
        active = commands >= 0
        require(not policy[~active].any(), "Policy after finish")
        exact(commands[active], prior.choose(policy[active]), "self-selected commands")
    else:
        exact(commands, data[mode], "prescribed commands")
        require("policy" not in rows, "Policy supplied to fixed-script test")
    trace = outcomes(starts, commands, rows["results"])
    for k, expected in trace.items():
        exact(rows[k], expected, mode+" "+k)
    require(rows["weights_sha256"].item() == digest, "Wrong checkpoint")
    sha = history(data, rows, mode == "free", sample)
    require(rows["history_sha256"].item() == sha, "Wrong imagined history")
    return summary(starts, lengths, trace)


@torch.inference_mode()
def verify(out, parent, vision, tick=None):
    with (vision/"vision_20000.pt").open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == prior.VISION, "Expected vm451")
    codec, model = initial(vision, "cpu")
    require(all(not m.training and not any(p.requires_grad for p in m.parameters())
                for m in (codec, model)), "Expected frozen evaluation")
    root = out/"eval"
    data, d, lengths = prior.probes(root)
    schedule = scripts(data, d, lengths)
    print("Verified both fixed paths and independently minimized timing changes", schedule, flush=True)
    accuracy = {}
    for t in TICKS if tick is None else (tick,):
        folder = root/str(t)
        weights = np.load(parent/"demo/weights"/f"{t}.npy", allow_pickle=False)
        array(weights, (check.WIDTH,), np.float32, "weights")
        require(np.isfinite(weights).all(), "Nonfinite predictor")
        digest = check.digest(weights)
        report = dict(tick=t, games=len(data["starts"]), schedule=schedule)
        accuracy[t] = {}
        samples = []

        def sample(x, y):
            samples.append((x.copy(), y.copy()))

        short = parent/f"eval/{t}/predictions.npz"
        originals = check.load(short) if short.is_file() else None
        for mode in MODES:
            rows = check.load(folder/(mode+".npz"))
            report[mode] = check_mode(data, mode, rows, lengths, digest, sample)
            if mode != "free":
                accuracy[t][mode] = rows["exact"]
            if originals is not None and mode != "wall":
                key = "dream" if mode == "walk" else "free"
                exact(rows["results"][:, :4], originals[key], "vm453 first four "+mode)
                if mode == "free":
                    exact(rows["policy"][:, :4], originals["free_policy"], "vm453 first four commands")
            print(t, mode, "prefixes", [report[mode]["prefix"][h-1] for h in HORIZONS],
                  "solved", report[mode]["totals"]["clicks"], flush=True)
        require(report == json.loads((folder/"summary.json").read_text()), "Incorrect step or horizon counts")
        xs, ys = (np.concatenate(items) for items in zip(*samples, strict=True))
        largest = 0
        for start in range(0, len(xs), 16):
            batch = slice(start, start+16)
            pixels, _ = check.predict(codec, model, weights, xs[batch])
            largest = max(largest, check.close_pixels(pixels[:, :1], ys[batch], "imagined paths"))
        print(t, "checked all policy and result histories,", len(xs), "CPU forecasts, max pixel difference",
              largest, "compared with vm453", originals is not None, flush=True)
    if tick is None:
        comparisons = {key: paired(*(accuracy[t][key] for t in TICKS)) for key in ("walk", "wall")}
        require(comparisons == json.loads((root/"paired.json").read_text()), "Incorrect paired comparisons")
        print("Matched both fixed scripts by maze, direction of change, and prefix length")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "parent", "vision"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--tick", type=int, choices=TICKS)
    verify(**vars(parser.parse_args()))
