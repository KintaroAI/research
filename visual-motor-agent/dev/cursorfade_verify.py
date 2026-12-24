"""Task 00436. Independently reconstruct command penalties, live behavior and training states."""
import argparse
from pathlib import Path

import numpy as np

import cursorloop_verify as base
from cursorloop_verify import C, CODES, R, SOURCE, V, WIDTH, digest, prior, read_json, require

LOOPS = "f8fdc14a0b08e7a8667c62b3516ca7804e788290e637be9eae6ba3c582acbb01"
START, SHORT, END = 50000, 56000, 150000
TICKS = (START, SHORT, 60000, 75000, 100000, 125000, 140000, END)
OPTIMIZER = (50001, SHORT, 100000, 149999, END)
TRAINED = ("Slow", "Fade")
ALPHA = {"Slow": 0., "Fade": .18, "Stuck": 0., "Rescue": .18}
INDEX = {code: k for k, code in enumerate(CODES[:5])}


def familiarity(boards, actions):
    """Recover the most recent successors from the path itself, ending at this observation."""
    result = np.zeros(5, np.float64)
    now = len(actions)
    for i, command in enumerate(actions):
        if boards[i] == boards[-1] and command in INDEX:
            successor = boards[i+1]
            ages = (now-j for j, seen in enumerate(boards) if seen == successor)
            result[INDEX[command]] = sum(2.**(-age/4) for age in ages)
    return result


def choose(scores):
    best = scores.argmax()
    return CODES[best] if np.count_nonzero(scores == scores[best]) == 1 else b"?"


def trajectory(levels, arm, starts, prefix, keys):
    n = len(levels)
    reset, repeated = np.zeros((2, n), bool)
    before, after = np.empty((2, n, 2), np.uint8)
    actual, proposed = np.empty((2, n), "S1")
    visits = np.empty((n, 5), np.float64)
    movement = {k: C.move(np.arange(36), k) for k in CODES}
    episodes = iter(starts)
    deadline = -len(prefix)
    for i in range(-len(prefix), n):
        if i == deadline:
            cursor, goal, second, third = next(episodes)
            path, commands = [], []
            deadline, leg = i+12, 1
            if i >= 0:
                reset[i] = True
        path.append(keys[cursor][goal])
        if i < 0:
            action = prefix[i]
        else:
            before[i] = cursor, goal
            visits[i] = familiarity(path, commands)
            proposed[i] = choose(levels[i])
            actual[i] = action = choose(levels[i]-ALPHA[arm]*visits[i])
        commands.append(action)
        cursor = movement[action][cursor]
        if action == b"C" and cursor == goal:
            goal = second if leg == 1 else third
            deadline = i+13 if leg == 1 else i+1
            leg += 1
        if i >= 0:
            after[i] = cursor, goal
            repeated[i] = keys[cursor][goal] in path
    return dict(before=before, after=after, actions=actual, proposed=proposed, reset=reset,
                repeated=repeated, familiarity=visits, update=np.full(n, arm in TRAINED, bool))


def stream(data, arm, starts, prefix, keys, signals):
    n = (END if arm in TRAINED else SHORT)-START
    raw = prior.array(data["squares"], (n, 4, 5, 8, 8), np.float32, "raw patches")
    require(raw.min() >= 0 and raw.max() <= 1, "Invalid raw brightness")
    levels = raw.mean((1, 3, 4), dtype=np.float64)
    expected = trajectory(levels, arm, starts, prefix, keys)
    require(set(data) == {*expected, "squares", "errors"}, "Unexpected recording fields")
    for k, value in expected.items():
        R.exact(data[k], value, arm+" "+k)
    errors = prior.array(data["errors"], (n, 3), np.float32, "live losses")
    require(errors.min() >= 0 and errors[:, 1:].max() <= 1, "Invalid prediction losses")
    for i in range(0, n, 2048):
        s = slice(i, min(i+2048, n))
        command = base.command_loss(raw[s], expected["actions"][s], signals[s])
        require((errors[s, 1]+1.e-8 >= errors[s, 2]/2+command).all(),
                "Pixel MSE cannot cover outcome and command")


def optimizer(path, t):
    with np.load(path, allow_pickle=False) as f:
        require(set(f.files) == {"weights", "m", "v", "steps"}, "Wrong Adam fields")
        steps = prior.array(f["steps"], (), np.int64, "Adam clock")
        require(steps.item() == 100000+t, "Wrong absolute Adam clock")
        result = {}
        for k in ("weights", "m", "v"):
            vector = prior.array(f[k], (WIDTH,), np.float32, k)
            if k == "v":
                require(vector.min() >= 0, "Negative second moment")
            result[k] = digest(vector)
        return result


def snapshots(folder, arm, saved):
    trained = arm in TRAINED
    ticks = TICKS if trained else (SHORT,)
    initial = START if trained else 100000
    count = END-START if trained else 0
    require({p.name for p in (folder/"weights").glob("*.npy")} ==
            {f"{t}.npy" for t in (START, *ticks)}, "Wrong predictor schedule")
    require({p.name for p in folder.glob("state_*.json")} ==
            {f"state_{t}.json" for t in (START, *ticks)}, "Wrong state schedule")
    checkpoints = OPTIMIZER if trained else ()
    require({p.name for p in (folder/"optimizer").glob("*.npz")} ==
            {f"{t}.npz" for t in checkpoints}, "Wrong optimizer schedule")
    weights = {}
    for t in sorted({START, *ticks}):
        vector = np.load(folder/f"weights/{t}.npy", allow_pickle=False)
        prior.array(vector, (WIDTH,), np.float32, "saved predictor")
        if t == START or not trained:
            R.exact(vector, saved[initial], arm+" parent weights")
        weights[t] = digest(vector)
        require(read_json(folder/f"state_{t}.json") == dict(tick=t, sha256=weights[t]),
                "Different predictor marker")
    if trained:
        require(len(set(weights.values())) == len(weights), "Unchanged training checkpoints")
    info = read_json(folder/"info.json")
    expected = dict(number=421, arm=arm, lr=3.e-6 if trained else 0., updates=count,
                    clock=100000+initial+count, start=START, end=ticks[-1], ticks=list(ticks),
                    parent=SOURCE, loops=LOOPS, vision=V.shared_vision.SHA256, alpha=ALPHA[arm],
                    half_life=4, sha256=weights[ticks[-1]])
    require("4090" in info["device"] and all(info[k] == v for k, v in expected.items()),
            "Changed branch settings or counts for "+arm)
    states = {}
    for t in checkpoints:
        states[t] = optimizer(folder/f"optimizer/{t}.npz", t)
        if t in weights:
            require(weights[t] == states[t]["weights"], "Adam state and predictor disagree")
    return weights, states


def match_control(loops, files, arm, data, weights):
    def source(name):
        return R.verified(loops, files, f"arms/{arm}/{name}")

    with np.load(source("stream.npz"), allow_pickle=False) as original:
        require(set(original.files) == set(data)-{"familiarity"}, "Different vm420 fields")
        for name in original.files:
            R.exact(data[name][:SHORT-START], original[name], f"vm420 {arm} {name}")
    for t in (START, SHORT):
        vector = np.load(source(f"weights/{t}.npy"), allow_pickle=False)
        require(weights[t] == digest(vector), f"Changed vm420 {arm} weights at {t}")


def paired(base_data, data, control, treatment):
    """A changed action first affects the feedback and update on its own turn."""
    changed = np.flatnonzero(data["actions"] != base_data["actions"])
    n = len(data["actions"])
    same = int(changed[0]) if changed.size else n
    for name in base_data:
        before = name in ("before", "squares", "proposed", "familiarity", "reset")
        end = min(same+int(before), n)
        for start in range(0, end, 2048):
            s = slice(start, min(start+2048, end))
            R.exact(data[name][s], base_data[name][s], "paired "+name)
    for reference, current in zip(control, treatment, strict=True):
        require(set(reference) == set(current), "Mismatched paired saves")
        for tick in current:
            if tick <= START+same:
                require(current[tick] == reference[tick], f"Different paired state at {tick}")
    return None if same == n else START+same+1


def run(out, parent, loops):
    starts, legal = C.trials()
    C.check_layouts(starts)
    files = R.manifest(loops, LOOPS)
    saved, _, (skip, prefix) = base.sources(parent, legal)
    # A completed episode needs at least two movement decisions and two clicks.
    pool = base.episodes(legal, skip, (END-START)//4+2)
    keys = [[image.tobytes() for image in row] for row in base.boards().reshape(36, 36, 64, 64)]
    signals = base.lights(END)[START:]
    for ref, experiment in (("Slow", "Fade"), ("Stuck", "Rescue")):
        for arm in (ref, experiment):
            folder = out/"arms"/arm
            with np.load(folder/"stream.npz", allow_pickle=False) as f:
                data = dict(f)
            stream(data, arm, pool, prefix, keys, signals)
            states = snapshots(folder, arm, saved)
            if arm == ref:
                match_control(loops, files, arm, data, states[0])
                original, control = data, states
                print(arm, "matched vm420 through", SHORT, flush=True)
            else:
                divergence = paired(original, data, control, states)
                print(arm, "first action difference from", ref, divergence, flush=True)
            print(arm, "verified", len(data["actions"]), "decisions,",
                  int(data["update"].sum()), "updates and", len(states[1]), "Adam snapshots", flush=True)
        del original, data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "parent", "loops"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(**vars(parser.parse_args()))
