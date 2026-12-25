"""Task 00447. Audit the extended demonstration stream and continuous learning into play."""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch

import cursorcold_verify as cold
import cursorpractice_audit as practice_audit
from cursorblock_audit import Table, window
from cursorblock_verify import R, V, WIDTH, digest, lights, prior, read_json, require, trajectory
from cursorloop_verify import command_loss
from cursorstretch import ARMS, AUDIT, DEMO_AUDIT, DEMOS, END, PARENT, PLAY, PRACTICE, PULSE, START
from cursorteach_verify import MIX, RATE, check_prediction, gradient, teacher


def demo_history(rows, blocks):
    """Represent the demonstration in the same board format as the independent play renderer."""
    c, goal, after, reset = rows.astype(np.int16).T
    actions = practice_audit.C.teacher(c, goal)
    before = np.column_stack((c, goal, blocks[:, 0]))
    following = np.column_stack((practice_audit.C.move(c, actions), after, blocks[:, 1]))
    carry = reset[1:] == 0
    R.exact(before[1:][carry], following[:-1][carry], "demonstration continuity")
    return dict(before=before, after=following, reset=reset, actions=actions)


def demonstrations(out, practice):
    """Rebuild all decisions, check held-out starts and verify the inherited pixels and history."""
    with np.load(out/"demos.npz", allow_pickle=False) as src:
        require(set(src.files) == {"teach", "blocks"}, "Changed demonstration fields")
        rows = prior.array(src["teach"], (END, 4), np.uint8, "demonstrations")
        starts, legal = practice_audit.C.trials()
        practice_audit.C.check_layouts(starts)
        practice_audit.C.demonstration(rows, 42202, starts, legal)
        blocks = practice_audit.blocks(rows)
        R.exact(src["blocks"], blocks, "demonstration obstacles")
    masks = practice_audit.S.lights(END)
    files = R.manifest(practice, PRACTICE)
    info = read_json(R.verified(practice, files, "practice/info.json"))
    with np.load(R.verified(practice, files, "practice/demos.npz"), allow_pickle=False) as old:
        R.exact(rows[:START], old["teach"], "original demonstration prefix")
        R.exact(blocks[:START], old["blocks"], "original obstacle prefix")
    ids = practice_audit.indices(rows[:START, 3])
    clips, _ = practice_audit.pixels(rows[:START], blocks[:START], masks[:START], ids, (START,))
    require(info["clips"] == clips and info["lights"] == digest(masks[:START])
            and info["ids"] == digest(ids), "Changed prefix pixels or histories")
    hits = rows[:, 0] == rows[:, 1]
    require(hits[:START].sum() == 22798 and hits.sum() == 113526
            and not hits[START-3:START].any() and not hits[-3:].any(), "Wrong clicks at handoff")
    hashes = dict(teach=digest(rows), blocks=digest(blocks), lights=digest(masks))
    print("Verified", START, "original histories,", END, "total demonstrations,",
          hits.sum(), "clicks, no held-out pairs or spawns.", flush=True)
    return hashes, hits, demo_history(rows, blocks), masks


def source(parent, files, arm, name):
    return R.verified(parent, files, f"demos/{arm}/{name}")


def starts(out, parent, files, arm, demos):
    """Compare both handoffs against their actual parent, including each arm's own teacher."""
    start, tick = (START, START) if demos else (END, 0)
    folder = out/("demos" if demos else "arms")/arm
    if demos:
        path = source(parent, files, arm, f"optimizer/{START}.npz")
        parent_id = PARENT
    else:
        path = out/"demos"/arm/f"optimizer/{END}.npz"
        parent_id = digest(path.read_bytes())
    initial = cold.state(path, start)
    if demos:
        copied = cold.state(folder/f"optimizer/{START}.npz", start)
        for key in cold.KEYS:
            R.exact(copied[key], initial[key], "inherited Adam "+key)
    R.exact(initial["weights"], np.load(folder/f"weights/{tick}.npy", allow_pickle=False),
            "student transfer")
    slow = None
    if arm != "Control":
        if demos:
            source(parent, files, arm, f"teacher/{START}.npy")
        slow = teacher(path.parent.parent, start)
        R.exact(teacher(folder, tick), slow, "teacher transfer")
        require(digest(slow) != digest(initial["weights"]), "Teacher reset to student")
    return initial, slow, parent_id


def settings(folder, demos, parent_id, hashes):
    arm = folder.name
    info = read_json(folder/"info.json")
    expected = dict(number=432, arm=arm, parent=parent_id, vision=V.shared_vision.SHA256)
    if demos:
        expected.update(ticks=list(DEMOS), updates=END-START, clock=END, seed=23301,
                        light_seed=42601, lr=cold.LR, **hashes)
    else:
        expected.update(ticks=list(PLAY), updates=END, clock=2*END, seed=43701,
                        light_seed=43702, lr=RATE, alpha=.18, half_life=4)
    if arm != "Control":
        expected.update(teacher_rate=MIX, penalty=1. if arm == "Reward" else cold.MEAN,
                        hit_penalty=.1 if arm == "Reward" else cold.MEAN, length=4 if arm == "Reward" else 0)
    require("3090" in info.pop("device") and info == expected, "Wrong settings for "+arm)


def snapshots(folder, demos):
    ticks, saves, base = (DEMOS, DEMO_AUDIT, 0) if demos else (PLAY, AUDIT, END)
    pulse = ticks[0]+PULSE
    guided = folder.name != "Control"
    teachers = {*ticks, *saves, pulse} if guided else set()
    for sub, pattern, files in (("weights", "*.npy", {f"{t}.npy" for t in ticks}),
                                ("", "state_*.json", {f"state_{t}.json" for t in ticks}),
                                ("optimizer", "*.npz", {f"{t}.npz" for t in saves}),
                                ("teacher", "*.npy", {f"{t}.npy" for t in teachers})):
        require({p.name for p in (folder/sub).glob(pattern)} == files, "Wrong snapshot schedule")
    require((folder/"pulse.npz").exists() == guided, "Wrong pulse snapshot")
    students = {}
    for t in (*saves, pulse) if guided else saves:
        path = folder/"pulse.npz" if t == pulse else folder/f"optimizer/{t}.npz"
        students[t] = digest(cold.state(path, base+t)["weights"])
    for t in ticks:
        w = np.load(folder/f"weights/{t}.npy", allow_pickle=False)
        sha = digest(prior.array(w, (WIDTH,), np.float32, "predictor"))
        require(read_json(folder/f"state_{t}.json") == dict(tick=t, sha256=sha), "Changed student marker")
        require(students.setdefault(t, sha) == sha, "Adam snapshot disagrees with predictor")
    require(len(set(students.values())) == len(students), "Repeated student snapshots")
    slow = {t: digest(teacher(folder, t)) for t in teachers}
    require(len(set(slow.values())) == len(teachers), "Stalled teacher")
    require(all(v != students[t] for t, v in slow.items()), "Teacher copied student")


def play_stream(data, signals):
    """Derive the full Explorer trajectory from forecast pixels on the unbroken stream."""
    n = len(signals)
    raw = prior.array(data["squares"], (n, 4, 5, 8, 8), np.float32, "command patches")
    require(raw.min() >= 0 and raw.max() <= 1, "Invalid command brightness")
    expected = trajectory(raw.mean((1, 3, 4), dtype=np.float64), "Explorer")
    require(set(data) == {*expected, "squares", "errors"}, "Wrong play stream fields")
    for key, value in expected.items():
        R.exact(data[key], value, "play "+key)
    errors = prior.array(data["errors"], (n, 3), np.float32, "play losses")
    require(errors.min() >= 0 and errors[:, 1:].max() <= 1, "Invalid prediction losses")
    for i in range(0, n, 2048):
        s = slice(i, i+2048)
        command = command_loss(raw[s], expected["actions"][s], signals[s])
        require((errors[s, 1]+1.e-8 >= errors[s, 2]/2+command).all(),
                "Pixel MSE cannot cover outcome and command")


def records(folder, parent, files, demo_hits, signals, gpu):
    with np.load(folder/"stream.npz", allow_pickle=False) as src:
        data = dict(src)
    hits = cold.schedule(folder.name, data, demo_hits)
    base = {k: v for k, v in data.items() if k not in ("teacher_loss", "penalty")}
    if demo_hits is not None:
        require(set(base) == {"errors"}, "Wrong demonstration stream fields")
        with np.load(source(parent, files, folder.name, "stream.npz"), allow_pickle=False) as old:
            require(set(old.files) == set(data), "Changed prefix fields")
            for key in old.files:
                R.exact(data[key][:START], old[key], "inherited "+key)
        errors = prior.array(data["errors"], (END, 3), np.float32, "demonstration losses")
        require(errors.min() >= 0 and errors[:, 1:].max() <= 1 and
                (errors[:, 1]+1.e-8 >= errors[:, 2]/2).all(), "Invalid demonstration losses")
    elif not gpu:
        play_stream(base, signals)
    print(folder.name, "checked", len(hits), "decisions,", hits.sum(), "hits.", flush=True)
    return data


def replay(folder, codec, net, teacher_net, initial, slow, data, history, signals, table):
    """Check forecasts and reconstruct the first 20 updates after each handoff and the last."""
    demos = history is not None
    ticks, base, rate = (DEMOS, 0, cold.LR) if demos else (PLAY, END, RATE)
    start = ticks[0]
    boards = history if demos else data

    def snapshot(t):
        name = "pulse.npz" if t == start+PULSE else f"optimizer/{t}.npz"
        return cold.state(folder/name, base+t)

    def observe(t, weights, ref):
        clip = window(t, table, boards["before"], boards["after"], boards["reset"],
                      None, boards["actions"], signals)
        frames = torch.from_numpy(clip[None]).cuda()
        if demos:
            cold.check_demo(codec, net, weights, frames, data["errors"][t-1])
        else:
            check_prediction(codec, net, weights, frames, data["squares"][t-1], data["errors"][t-1])
        if ref is None:
            losses, grad = prior.gradient(codec, net, weights, frames)
            R.exact(losses, data["errors"][t-1, :2], "control losses")
            return torch.from_numpy(grad).cuda()
        gap, grad = gradient(codec, net, teacher_net, weights, ref, frames, data["penalty"][t-1])
        R.exact(gap, data["teacher_loss"][t-1], "teacher losses")
        return grad

    def step(t, values, ref):
        grad = observe(t, values[0], ref)
        result = cold.advance(*values, grad, base+t, rate)
        if ref is not None:
            ref = torch.lerp(ref, result[0], MIX)
        if t in (start+1, END) or (t == start+PULSE and ref is not None):
            saved = snapshot(t)
            for key, value in zip(cold.KEYS, result, strict=True):
                R.exact(value.cpu().numpy(), saved[key], f"Adam {key} at {t}")
            if ref is not None:
                R.exact(ref.cpu().numpy(), teacher(folder, t), f"teacher at {t}")
            if t in (start+1, END):
                old = initial if t == start+1 else snapshot(t-1)
                errors = R.adam(old, saved, grad.cpu().numpy(), rate)
                print(folder.name, t, "float64 Adam maximum errors", errors, flush=True)
        return result, ref

    def tensors(saved):
        return tuple(torch.from_numpy(saved[k]).cuda() for k in cold.KEYS)

    def reference(t):
        return None if slow is None else torch.from_numpy(teacher(folder, t)).cuda()

    values = tensors(initial)
    ref = None if slow is None else torch.from_numpy(slow).cuda()
    for t in range(start+1, start+PULSE+1):
        values, ref = step(t, values, ref)
    observe(start+PULSE+1, values[0], ref)
    for t in ticks[1:-1]:
        weights = np.load(folder/f"weights/{t}.npy", allow_pickle=False)
        observe(t+1, torch.from_numpy(weights).cuda(), reference(t))
    step(END, tensors(snapshot(END-1)), reference(END-1))
    print(folder.name, "matched first", PULSE, "updates, sampled predictions and final update.", flush=True)


def run(out, parent, practice, vision, phase, gpu):
    demos = phase == "demos"
    if gpu:
        torch.use_deterministic_algorithms(True)
        require("3090" in torch.cuda.get_device_name(), "Use the original training card")
    codec, net = V.initial(vision, "cuda" if gpu else "cpu")
    frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    require(digest(torch.nn.utils.parameters_to_vector(net.parameters()).detach().cpu().numpy()) == cold.RANDOM,
            "Changed random seed or model")
    if gpu:
        teacher_net = copy.deepcopy(net).requires_grad_(False)
        net.requires_grad_(True)
        table = Table()
    files = R.manifest(parent, PARENT)
    hashes, hits, history, signals = demonstrations(out, practice) if demos else ({}, None, None, lights(END))
    for arm in ARMS:
        folder = out/("demos" if demos else "arms")/arm
        initial, slow, parent_id = starts(out, parent, files, arm, demos)
        settings(folder, demos, parent_id, hashes)
        data = records(folder, parent, files, hits, signals, gpu)
        if gpu:
            replay(folder, codec, net, teacher_net, initial, slow, data, history, signals, table)
        else:
            snapshots(folder, demos)
        V.check_base(codec, frozen)
        del data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "parent", "practice", "vision"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--phase", choices=("demos", "play"), required=True)
    parser.add_argument("--gpu", action="store_true")
    run(**vars(parser.parse_args()))
