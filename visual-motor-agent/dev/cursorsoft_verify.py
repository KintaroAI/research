"""Task 00449. Verify temperature decisions, continued game state and sampled online updates."""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch

import cursorcold_verify as cold
import cursorfork_verify as frozen
import cursorsoft
import square_check
from cursorblock_audit import Table, window
from cursorblock_verify import (END, OPTIMIZER, R, TICKS, V, WIDTH, command_loss, digest, lights,
                                prior, read_json, require, trajectory)
from cursorteach_verify import MIX, PULSE, RATE, SAVES, check_prediction, gradient, teacher
from cursortemp_verify import sample
from deepgrowth_scores import identical

ARMS = ("Greedy", "Mild")
START, AGE = 1000000, 500000
TEMP, SEED, TAPES = .01, 44901, 4
PLAY = ("before", "after", "reset", "actions")


def actions(scores, uniform):
    """Check the categorical CDF in batch, in the original U, D, L, R, C order."""
    which = sample(scores, np.full(len(scores), TEMP), uniform)
    return square_check.CODES[which]


def tape(trials, data, images, visits, samples):
    """Force the resampled choices through the independent deterministic replay.

    The recorded visit counts are provisional. The replay recomputes every count
    from sampled trajectories and compares them, including padding after a hit.
    """
    n = len(trials["starts"])
    raw = prior.array(data["brightness"], (n, 12, 5), np.float64, "pilot scores")
    require(raw.min() >= 0 and raw.max() <= 1, "Invalid pilot brightness")
    hit = prior.array(data["hit"], (n,), np.int16, "turn of hit")
    live = (hit[:, None] == 0) | (np.arange(12) < hit[:, None])
    require(not raw[~live].any(), "Nonzero pilot padding")
    uniform = np.random.default_rng(SEED).random((n, 12))
    adjusted = raw[live]-.18*data["familiarity"][live] if visits else raw[live]
    commands = actions(adjusted, uniform[live])
    forced = np.zeros_like(raw)
    forced[live] = commands[:, None] == square_check.CODES
    selected = []
    expected = frozen.play(trials, forced, images, True, False, selected)
    expected["proposed"][live] = frozen.choose(raw[live])
    greedy = np.zeros((n, 12), "S1")
    greedy[live] = frozen.choose(adjusted)
    expected.update(brightness=raw, greedy=greedy, uniform=uniform)
    identical(expected, data)

    # Pair the replay's sampled histories with real forecast readouts, not the
    # synthetic one-hot vectors used to drive its transitions.
    chosen = []
    for t in (0, 4, 8, 11):
        rows = np.flatnonzero(live[:, t])
        if len(rows):
            chosen.extend(raw[rows[np.unique(np.linspace(0, len(rows)-1, 4, dtype=int))], t])
    for (history, _), brightness in zip(selected, chosen, strict=True):
        samples.append((history, brightness.copy()))


def repeat(x):
    return np.concatenate([x]*TAPES)


def grid(out, fork, arm, pilot, path, images, vision):
    """The pilot repeats the grid four times. The final comparison is greedy throughout."""
    source = arm if pilot else "Ramp"
    folder = out/"pilot"/arm if pilot else out/"arms"/arm/"grid"

    def reference(name):
        return frozen.load(cursorsoft.reference(fork, f"{source}/grid/{name}.npz"))

    original = reference("inputs")
    trials = {k: repeat(x) if pilot else x for k, x in original.items() if k in ("starts", "past", "lights")}
    n = len(trials["starts"])
    require(n == 1920*(TAPES if pilot else 1), "Different detour count")
    samples, modes = [], {}
    for visits in (False, True):
        name = "carry_on" if visits else "carry_off"
        data = frozen.load(folder/f"{name}.npz")
        modes[visits] = data
        if pilot:
            tape(trials, data, images, visits, samples)
            previous = reference(name)
            # Frozen weights are shared with vm-00433, so the raw scores must
            # agree up to and including the first move sampled differently.
            base = {k: repeat(previous[k]) for k in ("brightness", "actions")}
            frozen.paired(data, base, np.ones(n, bool))
        else:
            expected = frozen.play(trials, data["brightness"], images, True, visits, samples)
            identical(dict(expected, brightness=data["brightness"]), data)
        print(arm, name, "verified", n, "attempts,", int((data["hit"] > 0).sum()), "hits.", flush=True)
    frozen.paired(modes[False], modes[True], np.ones(n, bool))
    frozen.forecasts(vision, path, samples)


def decisions(raw, visits, mild):
    scores = raw.mean((1, 3, 4), dtype=np.float64)
    adjusted = scores-.18*visits
    uniform = np.random.default_rng(SEED).random(len(scores))
    greedy = frozen.choose(adjusted)
    return dict(uniform=uniform, temperature=np.full(len(scores), TEMP if mild else 0.),
                greedy=greedy, proposed=frozen.choose(scores),
                actions=actions(adjusted, uniform) if mild else greedy)


def continuation(prefix, commands):
    """Regenerate the world from its seed. The prefix carries over RNG, timer and visits."""
    all_commands = np.concatenate([prefix["actions"], commands])
    forced = (all_commands[:, None] == square_check.CODES).astype(np.float64)
    regenerated = trajectory(forced, "Ordinary")
    start = len(prefix["actions"])
    for key in PLAY:
        R.exact(regenerated[key][:start], prefix[key], "parent "+key)
    R.exact(regenerated["actions"][start:], commands, "reconstructed commands")
    return {k: x[start:] for k, x in regenerated.items() if k != "proposed"}


def stream(arm, prefix, data, signals):
    raw = prior.array(data["squares"], (END, 4, 5, 8, 8), np.float32, "live command patches")
    require(raw.min() >= 0 and raw.max() <= 1, "Invalid command brightness")
    hits = cold.schedule("Ramp", data, None)
    choices = decisions(raw, data["familiarity"], arm == "Mild")
    expected = continuation(prefix, choices["actions"])
    expected.update(choices)
    require(set(data) == {*expected, "squares", "errors", "penalty", "teacher_loss"}, "Wrong fields")
    for k, x in expected.items():
        R.exact(data[k], x, arm+" "+k)
    errors = prior.array(data["errors"], (END, 3), np.float32, "live losses")
    require(errors.min() >= 0 and errors[:, 1:].max() <= 1, "Invalid live losses")
    for i in range(0, END, 2048):
        s = slice(i, i+2048)
        command = command_loss(raw[s], expected["actions"][s], signals[AGE:][s])
        require((errors[s, 1]+1.e-8 >= errors[s, 2]/2+command).all(), "Impossible outcome or command MSE")
    # Include the old partial attempt only after completion, drop any unfinished tail.
    rows, turns = frozen.completed({k: np.concatenate([prefix[k], data[k]]) for k in PLAY})
    end = rows + np.where(turns, turns, 12).astype(np.int64)
    require(np.count_nonzero((end > AGE) & (turns > 0)) == hits.sum(), "Wrong continuation hits")
    print(arm, "verified", END, "decisions,", int((end > AGE).sum()), "resolved attempts,",
          int(hits.sum()), "hits,", int((expected["actions"] != expected["greedy"]).sum()),
          "sampled changes.", flush=True)


def settings(folder, parent_hash):
    info = read_json(folder/"info.json")
    expected = dict(number=434, arm=folder.name, parent=parent_hash, vision=V.shared_vision.SHA256,
                    updates=END, ticks=list(TICKS), seed=43701, light_seed=43702, lr=RATE,
                    alpha=.18, half_life=4, teacher_rate=MIX, length=0, penalty=cold.MEAN,
                    hit_penalty=cold.MEAN, clock=START+END, sample_seed=SEED, start=START,
                    prior=AGE, temp=TEMP if folder.name == "Mild" else 0.)
    require("3090" in info.pop("device") and info == expected, "Wrong settings for "+folder.name)


def state(folder, t):
    path = folder/"pulse.npz" if t == PULSE else folder/f"optimizer/{t}.npz"
    return cold.state(path, START+t)


def snapshots(folder):
    for sub, pattern, files in (("weights", "*.npy", {f"{t}.npy" for t in TICKS}),
                                ("", "state_*.json", {f"state_{t}.json" for t in TICKS}),
                                ("optimizer", "*.npz", {f"{t}.npz" for t in OPTIMIZER}),
                                ("teacher", "*.npy", {f"{t}.npy" for t in SAVES})):
        require({p.name for p in (folder/sub).glob(pattern)} == files, "Wrong snapshot schedule")
    states = {}
    for t in (*OPTIMIZER, PULSE):
        values = state(folder, t)
        states[t] = {k: digest(values[k]) for k in cold.KEYS}
    for t in TICKS:
        weights = np.load(folder/f"weights/{t}.npy", allow_pickle=False)
        sha = digest(prior.array(weights, (WIDTH,), np.float32, "student"))
        require(read_json(folder/f"state_{t}.json") == dict(tick=t, sha256=sha), "Changed student marker")
        require(states.setdefault(t, dict(weights=sha))["weights"] == sha, "Adam and student disagree")
    for t in SAVES:
        states[t]["teacher"] = digest(teacher(folder, t))
        require(states[t]["teacher"] != states[t]["weights"], "Teacher copied student")
    for k in ("weights", "teacher"):
        require(len({x[k] for x in states.values()}) == len(SAVES), "Unchanged "+k)
    return states


def paired(both, saved):
    left, right = (both[arm] for arm in ARMS)
    changed = np.flatnonzero(left["actions"] != right["actions"])
    first = int(changed[0]) if len(changed) else END
    for key in left.keys()-{"temperature"}:
        known = key in ("squares", "reset", "before", "proposed", "greedy", "familiarity", "uniform")
        stop = min(first+int(known), END)
        R.exact(left[key][:stop], right[key][:stop], "matched prefix "+key)
    for t, x in saved["Greedy"].items():
        if t <= first:
            require(x == saved["Mild"][t], f"Different paired snapshots at {t}")
    if first < END:
        require(right["actions"][first] != right["greedy"][first], "First divergence unrelated to sampling")
        print("First differing action at continuation tick", first+1, flush=True)
    else:
        print("No differing actions.", flush=True)


def replay(folder, codec, net, teacher_net, initial, slow, prefix, data, signals, table):
    """Restore old visual context and audit Adam and post-update teacher outside the training graph."""
    history = {k: np.concatenate([prefix[k], data[k]]) for k in PLAY}

    def observe(t, weights, ref):
        clip = window(AGE+t, table, history["before"], history["after"], history["reset"],
                      None, history["actions"], signals)
        frames = torch.from_numpy(clip[None]).cuda()
        check_prediction(codec, net, weights, frames, data["squares"][t-1], data["errors"][t-1])
        gap, grad = gradient(codec, net, teacher_net, weights, ref, frames, data["penalty"][t-1])
        R.exact(gap, data["teacher_loss"][t-1], "teacher losses")
        return grad

    def step(t, current, ref):
        grad = observe(t, current[0], ref)
        result = cold.advance(*current, grad, START+t, RATE)
        ref = torch.lerp(ref, result[0], MIX)
        if t in (1, PULSE, END):
            saved = state(folder, t)
            for k, x in zip(cold.KEYS, result, strict=True):
                R.exact(x.cpu().numpy(), saved[k], f"Adam {k} at {t}")
            R.exact(ref.cpu().numpy(), teacher(folder, t), f"teacher at {t}")
            if t in (1, END):
                previous = initial if t == 1 else state(folder, t-1)
                errors = R.adam(previous, saved, grad.cpu().numpy(), RATE)
                print(folder.name, t, "float64 Adam maximum errors", errors, flush=True)
        return result, ref

    def tensors(values):
        return tuple(torch.from_numpy(values[k]).cuda() for k in cold.KEYS)

    current, ref = tensors(initial), torch.from_numpy(slow).cuda()
    for t in range(1, PULSE+1):
        current, ref = step(t, current, ref)
    observe(PULSE+1, current[0], ref)
    for t in TICKS[1:-1]:
        w = np.load(folder/f"weights/{t}.npy", allow_pickle=False)
        observe(t+1, torch.from_numpy(w).cuda(), torch.from_numpy(teacher(folder, t)).cuda())
    step(END, tensors(state(folder, END-1)), torch.from_numpy(teacher(folder, END-1)).cuda())
    print(folder.name, "verified inherited history, sampled predictions and boundary updates.", flush=True)


def classic(folder, parent, files):
    """Replay both standard exams at every checkpoint, matching the inherited forecasts exactly."""
    starts, images, standard_light, block_light = frozen.block._fixtures()
    for t in TICKS:
        for prefix in ("", "block_"):
            data = frozen.load(folder/f"forecasts/{prefix}{t}.npz")
            if not t:
                path = R.verified(parent, files, f"arms/Ramp/forecasts/{prefix}{AGE}.npz")
                identical(data, frozen.load(path))
            if prefix:
                frozen.block.recount_blocks(data, images, block_light)
            else:
                square_check.recount(data, starts, images, standard_light)


def run(out, parent, fork, vision, pilot, gpu):
    files = R.manifest(parent, frozen.PARENT)
    table = Table()
    if pilot:
        for arm in frozen.ARMS:
            path = R.verified(parent, files, f"arms/{arm}/weights/{AGE}.npy")
            grid(out, fork, arm, True, path, table.images, vision)
        return

    def source(name):
        return R.verified(parent, files, "arms/Ramp/"+name)

    path = source(f"optimizer/{AGE}.npz")
    initial = cold.state(path, START)
    R.exact(initial["weights"], np.load(source(f"weights/{AGE}.npy"), allow_pickle=False),
            "inherited student and optimizer")
    source(f"teacher/{AGE}.npy")
    slow = teacher(parent/"arms"/"Ramp", AGE)
    with np.load(source("stream.npz"), allow_pickle=False) as old:
        prefix = {k: old[k] for k in PLAY}
    require(len(prefix["actions"]) == AGE, "Wrong prefix length")
    signals = lights(AGE+END)
    if gpu:
        torch.use_deterministic_algorithms(True)
        require("3090" in torch.cuda.get_device_name(), "Use the original training card")
        codec, net = V.initial(vision, "cuda")
        fixed = {k: x.cpu().clone() for k, x in codec.state_dict().items()}
        teacher_net = copy.deepcopy(net).requires_grad_(False)
        net.requires_grad_(True)
    both, saved = {}, {}
    for arm in ARMS:
        folder = out/"arms"/arm
        settings(folder, files[f"arms/Ramp/optimizer/{AGE}.npz"])
        R.exact(initial["weights"], np.load(folder/"weights/0.npy", allow_pickle=False), "student transfer")
        R.exact(teacher(folder, 0), slow, "teacher transfer")
        data = frozen.load(folder/"stream.npz")
        if gpu:
            replay(folder, codec, net, teacher_net, initial, slow, prefix, data, signals, table)
            V.check_base(codec, fixed)
        else:
            stream(arm, prefix, data, signals)
            saved[arm] = snapshots(folder)
            both[arm] = data
            classic(folder, parent, files)
            grid(out, fork, arm, False, folder/f"weights/{END}.npy", table.images, vision)
    if not gpu:
        paired(both, saved)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "parent", "fork", "vision"):
        parser.add_argument("--"+arg, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--gpu", action="store_true")
    run(**vars(parser.parse_args()))
