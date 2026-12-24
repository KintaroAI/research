"""Task 00435. CPU checks of paired live intervention trajectories and inherited weights."""
import argparse
from pathlib import Path

import numpy as np

from selfplay_verify import C, R, V, WIDTH, boards, digest, lights, prior, read_json, require, simulate

SOURCE = "41705aaa1b4de7f6cb88be25a409200e01f606edda8f1a3ce274fe36e1c8d6f3"
ARMS = "Normal Frozen Slow Mask Hold Skip Try Rest Both Stuck Escape".split()
FROZEN = ("Frozen", "Stuck", "Escape")
LATE = ("Stuck", "Escape")
START, END, EVENT = 50000, 56000, 54274
TICKS = (50000, 54000, 54273, 54274, 54275, 54276, 54277, 54278, 54280, 54284, 54300, 55000, 56000)
CODES = np.frombuffer(b"UDLRC?", "S1")


def sources(parent, legal):
    files = R.manifest(parent, SOURCE)

    def source(name):
        return R.verified(parent, files, f"Lit/Live/{name}")

    weights = {t: np.load(source(f"weights/{t}.npy"), allow_pickle=False) for t in (START, 100000)}
    for t in weights:
        with np.load(source(f"audit/{t}.npz"), allow_pickle=False) as state:
            for k in ("m", "v", "weights"):
                prior.array(state[k], (WIDTH,), np.float32, k)
            R.exact(state["weights"], weights[t], f"vm419 Lit optimizer at {t}")
            require(state["v"].min() >= 0, "Negative parent second moment")
    with np.load(source("stream.npz"), allow_pickle=False) as raw:
        actions = raw["actions"][:END]
        old, new, reset = simulate(actions, legal)
        for key, value in zip(("before", "after", "reset"), (old, new, reset), strict=True):
            R.exact(raw[key][:END], value, "vm419 "+key)
        reference = {k: raw[k][START:END].copy() for k in ("squares", "actions", "before", "after", "reset")}
    reference["errors"] = np.load(source("trace.npy"), allow_pickle=False)[START:END, :2]
    # Continue the current episode including the actions from before this fork.
    first = np.flatnonzero(reset[:START])[-1]
    return weights, reference, (int(reset[:first].sum()), actions[first:START])


def episodes(legal, skip, n):
    """Draw all follow-up targets at reset, whether the episode reaches them or not."""
    rng = np.random.default_rng(43401)
    pools = [legal[legal[:, 0] == c, 1] for c in range(36)]
    result = []
    for i in range(skip+n):
        a, b = legal[rng.integers(len(legal))]
        c = rng.choice(pools[b])
        d = rng.choice(pools[c])
        if i >= skip:
            result.append((a, b, c, d))
    return result


def choose(levels, used, inhibit):
    """Rank in UDLRC order on equal scores. An unresolved tie still costs a turn."""
    if len(used) == 5:
        used.clear()
    order = np.argsort(-levels, kind="stable")
    decision = 5 if levels[order[0]] == levels[order[1]] else order[0]
    actual = (next(k for k in order if k not in used)
              if inhibit and decision in used else decision)
    if actual != 5:
        used.add(actual)
    return CODES[decision], CODES[actual]


def trajectory(levels, inhibit, starts, prefix, keys):
    """Independently execute proposals with episode-local memory of visible boards."""
    n = len(levels)
    before = np.empty((n, 2), np.uint8)
    after = np.empty_like(before)
    actions = np.empty(n, "S1")
    proposed = np.empty_like(actions)
    reset, repeated = np.zeros((2, n), bool)
    move = {k: C.move(np.arange(36), k) for k in CODES}
    episodes_left = iter(starts)
    deadline = -len(prefix)
    for i in range(-len(prefix), n):
        if i == deadline:
            c, t, second, third = next(episodes_left)
            memory = {}
            deadline, leg = i+12, 1
            if i >= 0:
                reset[i] = True
        tried = memory.setdefault(keys[c][t], set())
        if i < 0:
            action = prefix[i]
            if action != b"?":
                tried.add(np.flatnonzero(CODES == action).item())
        else:
            before[i] = c, t
            proposed[i], action = choose(levels[i], tried, inhibit)
            actions[i] = action
        c = move[action][c]
        if action == b"C" and c == t:
            t = second if leg == 1 else third
            deadline = i+13 if leg == 1 else i+1
            leg += 1
        if i >= 0:
            after[i] = c, t
            repeated[i] = keys[c][t] in memory
    return dict(actions=actions, proposed=proposed, reset=reset, before=before, after=after,
                repeated=repeated)


def updates(arm, repeated):
    times = START+1+np.arange(len(repeated))
    if arm in FROZEN:
        return np.zeros_like(repeated)
    if arm in ("Rest", "Both"):
        return ~repeated
    if arm == "Skip":
        return times != EVENT
    if arm == "Hold":
        return times < EVENT
    return np.ones_like(repeated)


def command_loss(patches, actions, signals):
    """Contribution of all five first-clip command squares to the full pixel MSE."""
    target = np.full_like(patches, 48)
    for j, code in enumerate(CODES[:5]):
        rows = actions == code
        target[rows, :, j] = signals[rows]
    target /= 255
    target -= patches
    np.square(target, out=target)
    return target.sum((1, 2, 3, 4), dtype=np.float64)/(8*64*64)


def check_stream(data, arm, starts, prefix, keys, signals):
    n = len(signals)
    patches = prior.array(data["squares"], (n, 4, 5, 8, 8), np.float32, "forecast squares")
    require(0 <= patches.min() and patches.max() <= 1, "Invalid patch values")
    levels = patches.sum(axis=(1, 3, 4), dtype=np.float64)
    expected = trajectory(levels, arm in ("Try", "Both", "Escape"), starts, prefix, keys)
    expected["update"] = updates(arm, expected["repeated"])
    require(set(data) == {*expected, "squares", "errors"}, "Unexpected stream fields")
    for k, v in expected.items():
        R.exact(data[k], v, arm+" "+k)
    errors = prior.array(data["errors"], (n, 3), np.float32, "losses")
    require(errors.min() >= 0 and errors[:, 1:].max() <= 1, "Invalid prediction error")
    loss = command_loss(patches, expected["actions"], signals)
    # Outcome pixels account for exactly half of the denominator. The rest is nonnegative.
    minimum = errors[:, 2]/2 + (0 if arm == "Mask" else loss)
    require((errors[:, 1] >= minimum-1.e-8).all(), "Pixel MSE cannot cover reported outcomes")
    return loss


def rate(arm):
    return 0 if arm in FROZEN else 3.e-6 if arm == "Slow" else 3.e-5


def weights(folder, arm, saved, update):
    ticks = TICKS if arm == "Normal" else (END,)
    times = sorted({START, EVENT-1, EVENT, *ticks})
    paths = folder/"weights"
    require({f.name for f in paths.glob("*.npy")} == {f"{t}.npy" for t in times},
            f"Unexpected {arm} weights")
    initial = 100000 if arm in LATE else START
    hashes = {}
    prev = START
    for t in times:
        vector = np.load(paths/f"{t}.npy", allow_pickle=False)
        prior.array(vector, (WIDTH,), np.float32, "saved predictor")
        hashes[t] = digest(vector)
        if t == START:
            R.exact(vector, saved[initial], arm+" inherited weights")
        else:
            require((hashes[prev] != hashes[t]) == update[prev-START:t-START].any(),
                    f"Unexpected weight change for {arm} at {t}")
        prev = t
    info = read_json(folder/"info.json")
    expected = dict(number=420, arm=arm, parent=SOURCE, vision=V.shared_vision.SHA256,
                    lr=rate(arm), start=START, end=END, updates=int(update.sum()),
                    clock=100000+initial+int(update.sum()), ticks=list(ticks), sha256=hashes[END])
    require("4090" in info["device"] and all(info[k] == v for k, v in expected.items()),
            "Different settings or update counts for "+arm)
    return hashes


def paired(arm, data, ids, base, base_ids, loss):
    """Check the entire common prefix including proposals before the first changed update."""
    split = (data["actions"] != base["actions"]) | (data["update"] != base["update"])
    if arm in ("Frozen", "Slow", "Mask"):
        split[0] = True
    different = np.flatnonzero(split)
    equal = different[0] if len(different) else len(split)
    for k in ("squares", "before", "proposed", "reset"):
        R.exact(data[k][:equal+1], base[k][:equal+1], arm+" common "+k)
    shared = equal+int(equal < len(split) and data["actions"][equal] == base["actions"][equal])
    if arm == "Mask":
        left, right = data["errors"][0], base["errors"][0]
        R.exact(left[::2], right[::2], "mask latent and board errors")
        require(abs(right[1]-left[1]-loss[0]) < 1.e-8, "Wrong masked pixel error")
    else:
        R.exact(data["errors"][:shared], base["errors"][:shared], arm+" common errors")
    for t in ids.keys() & base_ids.keys():
        if t <= START+equal:
            require(ids[t] == base_ids[t], f"Different shared weights for {arm} at {t}")
    return START+equal


def run(out, parent):
    starts, legal = C.trials()
    C.check_layouts(starts)
    saved, reference, (skip, prefix) = sources(parent, legal)
    episodes_pool = episodes(legal, skip, END-START+2)
    keys = [[image.tobytes() for image in row] for row in boards().reshape(36, 36, 64, 64)]
    signals = lights(END)[START:]
    controls = {}
    for arm in ARMS:
        folder = out/"arms"/arm
        with np.load(folder/"stream.npz", allow_pickle=False) as f:
            data = dict(f)
        loss = check_stream(data, arm, episodes_pool, prefix, keys, signals)
        ids = weights(folder, arm, saved, data["update"])
        if arm == "Normal":
            for k, value in reference.items():
                current = data[k][:, :2] if k == "errors" else data[k]
                R.exact(current, value, "vm419 Lit "+k)
            print("Matched the vm419 Lit stream and both training losses", flush=True)
        elif arm != "Stuck":
            other = {"Escape": "Stuck", "Both": "Rest"}.get(arm, "Normal")
            common = paired(arm, data, ids, *controls[other], loss)
            if arm in ("Hold", "Skip", "Try"):
                expected = EVENT if arm == "Try" else EVENT-1
                require(common == expected, "Wrong split around controlled update")
            if arm == "Skip":
                paired(arm, data, ids, *controls["Hold"], loss)
        if arm in ("Normal", "Hold", "Rest", "Stuck"):
            controls[arm] = data, ids
        print(arm, len(signals), "verified decisions,", int(data["update"].sum()), "updates and",
              int(data["repeated"].sum()), "repeated outcomes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "parent"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(**vars(parser.parse_args()))
