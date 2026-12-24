"""Task 00437. Replay every live decision directly from the saved command patches."""
import argparse
from functools import cache
from pathlib import Path

import numpy as np

from cursorfade_verify import choose, familiarity, optimizer
from cursorloop_verify import CODES, command_loss
from selfplay_verify import C, PARENT, R, V, WIDTH, digest, inherited, prior, read_json, require

TICKS = (0, 500, 3000, 6000, 12000, 25000, 50000, 75000, 100000)
OPTIMIZER = (1, 50000, 99999, 100000)
END = 100000
ALPHA = {"Ordinary": 0., "Explorer": .18}
RESERVED = {(g, b) for g in range(36)
            for b in (g ^ 1, 6*((g//6) ^ 1)+g % 6)}


@cache
def pools(cursor):
    """Partition legal layouts by the geometry of the original L-shaped path."""
    y, x = divmod(cursor, 6)
    choices = [], []
    for goal in range(36):
        if goal == cursor:
            continue
        r, c = divmod(goal, 6)
        for block in range(36):
            if block in (goal, cursor) or (goal, block) in RESERVED:
                continue
            i, j = divmod(block, 6)
            horizontal = i == y and min(x, c) <= j <= max(x, c)
            vertical = j == c and min(y, r) <= i <= max(y, r)
            choices[horizontal or vertical].append((goal, block))
    return choices


def draw(rng, cursor, previous):
    candidates = pools(cursor)[rng.integers(2)]
    valid = [pair for pair in candidates if pair[1] != previous]
    return valid[rng.integers(len(valid))]


def trajectory(levels, arm):
    """Rebuild the stream without reading recorded moves, positions or visit counts."""
    rng = np.random.default_rng(43701)
    n = len(levels)
    before, after = np.empty((2, n, 3), np.uint8)
    reset, repeated = np.zeros((2, n), bool)
    actions, proposed = np.empty((2, n), "S1")
    visits = np.empty((n, 5), np.float64)
    movement = {k: C.move(np.arange(36), k) for k in CODES}
    block, timeout = None, 0
    for i, brightness in enumerate(levels):
        if i == timeout:
            reset[i] = True
            cursor = int(rng.integers(36))
            goal, block = draw(rng, cursor, block)
            path, commands = [], []
            timeout = i+12
        # A triple uniquely identifies an unlit board with the obstacle visible.
        before[i] = cursor, goal, block
        path.append((cursor, goal, block))
        visits[i] = familiarity(path, commands)
        proposed[i] = choose(brightness)
        actions[i] = action = choose(brightness-ALPHA[arm]*visits[i])
        commands.append(action)
        destination = movement[action][cursor]
        if destination != block:
            cursor = int(destination)
        if action == b"C" and cursor == goal:
            goal, block = draw(rng, cursor, block)
            path, commands = [], []
            timeout = i+13
        after[i] = cursor, goal, block
        repeated[i] = (cursor, goal, block) in path
    return dict(before=before, after=after, actions=actions, proposed=proposed, reset=reset,
                repeated=repeated, familiarity=visits, update=np.ones(n, bool))


def lights(n):
    rng = np.random.default_rng(43702)
    signals = np.full((n*4, 64), 48, np.uint8)
    for frame in signals:
        frame[rng.permutation(64)[:48]] = 225
    return signals.reshape(n, 4, 8, 8)


def stream(data, arm, signals):
    raw = prior.array(data["squares"], (END, 4, 5, 8, 8), np.float32, "raw command patches")
    require(raw.min() >= 0 and raw.max() <= 1, "Invalid command brightness")
    expected = trajectory(raw.mean((1, 3, 4), dtype=np.float64), arm)
    require(set(data) == {*expected, "squares", "errors"}, "Unexpected stream fields")
    for k, value in expected.items():
        R.exact(data[k], value, arm+" "+k)
    errors = prior.array(data["errors"], (END, 3), np.float32, "live losses")
    require(errors.min() >= 0 and errors[:, 1:].max() <= 1, "Invalid prediction losses")
    for i in range(0, END, 2048):
        s = slice(i, i+2048)
        command = command_loss(raw[s], expected["actions"][s], signals[s])
        require((errors[s, 1]+1.e-8 >= errors[s, 2]/2+command).all(),
                "Pixel MSE cannot cover outcome and command")


def snapshots(folder, arm, initial, *, number=422, parent_hash=PARENT):
    for sub, pattern, names in (("weights", "*.npy", {f"{t}.npy" for t in TICKS}),
                                ("", "state_*.json", {f"state_{t}.json" for t in TICKS}),
                                ("optimizer", "*.npz", {f"{t}.npz" for t in OPTIMIZER})):
        require({p.name for p in (folder/sub).glob(pattern)} == names, "Wrong checkpoint schedule")
    weights = {}
    for t in TICKS:
        vector = np.load(folder/f"weights/{t}.npy", allow_pickle=False)
        prior.array(vector, (WIDTH,), np.float32, "saved predictor")
        if t == 0:
            R.exact(vector, initial["weights"], arm+" initial weights")
        weights[t] = digest(vector)
        require(read_json(folder/f"state_{t}.json") == dict(tick=t, sha256=weights[t]),
                "Different predictor marker")
    require(len(set(weights.values())) == len(weights), "Unchanged training checkpoints")
    states = {}
    for t in OPTIMIZER:
        states[t] = optimizer(folder/f"optimizer/{t}.npz", t)
        if t in weights:
            require(weights[t] == states[t]["weights"], "Adam state and predictor disagree")
    info = read_json(folder/"info.json")
    expected = dict(number=number, arm=arm, lr=3.e-6, updates=END, clock=100000+END,
                    ticks=list(TICKS), parent=parent_hash, vision=V.shared_vision.SHA256,
                    seed=43701, light_seed=43702, alpha=ALPHA[arm], half_life=4)
    require("4090" in info["device"] and all(info[k] == v for k, v in expected.items()),
            "Different training settings or counts for "+arm)
    return weights, states


def paired(first, second, control, treatment):
    """Compare observations up to the first differing command and feedback before it."""
    changed = np.flatnonzero(first["actions"] != second["actions"])
    n = len(first["actions"])
    same = int(changed[0]) if changed.size else n
    for field in first:
        predicted = field in ("before", "reset", "familiarity", "squares", "proposed")
        end = min(same+int(predicted), n)
        for i in range(0, end, 2048):
            s = slice(i, min(i+2048, end))
            R.exact(first[field][s], second[field][s], "paired "+field)
    for left, right in zip(control, treatment, strict=True):
        require(left.keys() == right.keys(), "Mismatched paired saves")
        for tick in left:
            if tick <= same:
                require(left[tick] == right[tick], f"Different paired state at {tick}")
    return None if same == n else same+1


def run(out, parent):
    verify_arms(out, inherited(parent), number=422, parent_hash=PARENT)


def verify_arms(out, initial, *, number, parent_hash):
    require(initial["mask"].all() and (initial["steps"] == 100000).all(),
            "Incomplete inherited Adam state")
    signals = lights(END)
    for arm in ("Ordinary", "Explorer"):
        folder = out/"arms"/arm
        with np.load(folder/"stream.npz", allow_pickle=False) as f:
            data = dict(f)
        stream(data, arm, signals)
        states = snapshots(folder, arm, initial, number=number, parent_hash=parent_hash)
        if arm == "Ordinary":
            first, control = data, states
        else:
            print("First changed action", paired(first, data, control, states), flush=True)
        print(arm, "verified", len(data["actions"]), "decisions,",
              int(data["update"].sum()), "updates and", len(states[1]), "Adam snapshots", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "parent"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(**vars(parser.parse_args()))
