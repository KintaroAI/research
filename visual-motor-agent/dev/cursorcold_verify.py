"""Task 00446. Verify cold demonstration training and uninterrupted learning into play."""
import argparse
import copy
import math
from pathlib import Path

import numpy as np
import torch

import cursorpractice_audit as practice_audit
from cursorblock_audit import Table, window
from cursorblock_verify import END, OPTIMIZER, R, TICKS, V, WIDTH, digest, lights, prior, read_json, require, stream
from cursorboost_verify import PRACTICE, PULSE
from cursorteach_verify import MIX, RATE, SAVES, check_prediction, gradient, teacher

ARMS = ("Control", "Mean", "Ramp", "Reward")
RANDOM = "734f19325d402c2a6bc1d1a17ceca28f94b48b0d74c0251db88611cf6acc4efa"
LR = 3.e-5
MEAN = .571546
RAMP = 20000
KEYS = ("weights", "m", "v")
REPLAY = (*range(1, PULSE+2), *(t+1 for t in TICKS[1:-1]), END)


def demonstrations(practice):
    """Use only the two archive entries describing the demonstrations, never a trained predictor."""
    files = R.manifest(practice, PRACTICE)
    info = read_json(R.verified(practice, files, "practice/info.json"))
    with np.load(R.verified(practice, files, "practice/demos.npz"), allow_pickle=False) as src:
        require(set(src.files) == {"teach", "blocks"}, "Wrong demonstration fields")
        rows = prior.array(src["teach"], (END, 4), np.uint8, "demonstrations")
        blocks = practice_audit.blocks(rows)
        R.exact(src["blocks"], blocks, "demonstration obstacles")
    starts, legal = practice_audit.C.trials()
    practice_audit.C.check_layouts(starts)
    practice_audit.C.demonstration(rows, 42202, starts, legal)
    masks = practice_audit.S.lights(END)
    ids = practice_audit.indices(rows[:, 3])
    checksum, windows = practice_audit.pixels(rows, blocks, masks, ids, REPLAY)
    hashes = dict(clips=checksum, lights=digest(masks), ids=digest(ids))
    require(all(info[k] == v for k, v in hashes.items()), "Changed demonstrations")
    hits = rows[:, 0] == rows[:, 1]
    R.exact(hits, rows[:, 1] != rows[:, 2], "demonstration hits")
    require(hits.sum() == 22798 and hits[-4] and not hits[-3:].any(), "Unexpected last hit or count")
    print("Matched", END, "demonstrations,", 3*END, "clips and", hits.sum(), "successful clicks.", flush=True)
    return hashes, hits, windows


def schedule(arm, data, demo_hits):
    """Compute reward windows from the decisions themselves. The ramp runs just once."""
    require(arm in ARMS, "Unknown arm")
    if demo_hits is None:
        cursor, goal, _ = data["before"].T
        hits = (data["actions"] == b"C") & (cursor == goal)
        R.exact(hits, goal != data["after"][:, 1], "target refresh")
    else:
        hits = demo_hits
    if arm == "Control":
        require("teacher_loss" not in data and "penalty" not in data, "Teacher in control stream")
        return hits
    n = len(hits)
    if arm == "Reward":
        recent = np.convolve(hits, np.ones(4, np.int32))[:n]
        expected = np.where(recent > 0, .1, 1.)
    elif arm == "Ramp" and demo_hits is not None:
        expected = MEAN * np.minimum(np.arange(n), RAMP-1) / (RAMP-1)
    else:
        expected = np.full(n, MEAN)
    R.exact(data["penalty"], expected.astype(np.float32), arm+" penalty")
    gap = prior.array(data["teacher_loss"], (n, 2), np.float32, "disagreement")
    require(gap.min() >= 0 and gap[:, 1].max() <= 1, "Invalid disagreement")
    return hits


def settings(folder, demos, parent, hashes):
    arm = folder.name
    info = read_json(folder/"info.json")
    expected = dict(number=431, arm=arm, parent=parent, vision=V.shared_vision.SHA256,
                    ticks=list(TICKS), updates=END)
    if demos:
        expected.update(clock=END, seed=23301, light_seed=42601, lr=LR, **hashes)
    else:
        expected.update(clock=2*END, seed=43701, light_seed=43702, lr=RATE, alpha=.18, half_life=4)
    if arm != "Control":
        expected.update(teacher_rate=MIX, penalty=1. if arm == "Reward" else MEAN,
                        hit_penalty=.1 if arm == "Reward" else MEAN, length=4 if arm == "Reward" else 0)
        if demos:
            expected.update(ramp=RAMP if arm == "Ramp" else 0)
    require("3090" in info.pop("device") and info == expected, "Wrong settings for "+arm)


def state(path, clock):
    with np.load(path, allow_pickle=False) as src:
        require(set(src.files) == {*KEYS, "steps"}, "Wrong Adam fields")
        require(prior.array(src["steps"], (), np.int64, "Adam clock").item() == clock, "Wrong Adam age")
        values = {k: prior.array(src[k], (WIDTH,), np.float32, k) for k in KEYS}
    require(values["v"].min() >= 0, "Negative second moment")
    if clock == 0:
        require(digest(values["weights"]) == RANDOM, "Different random initialization")
        require(not values["m"].any() and not values["v"].any(), "Nonzero initial moments")
    return dict(values, mask=np.ones(WIDTH, bool), steps=np.full(WIDTH, clock, np.int32))


def starts(out, arm, demos):
    """At the boundary the student and teacher have different, arm-specific parents."""
    source = out/"demos"/arm
    tick = 0 if demos else END
    path = source/f"optimizer/{tick}.npz"
    initial = state(path, tick)
    R.exact(initial["weights"], np.load(source/f"weights/{tick}.npy", allow_pickle=False),
            "practice weights and Adam state")
    slow = None
    if arm != "Control":
        slow = teacher(source, tick)
        if demos:
            R.exact(slow, initial["weights"], "random teacher copy")
        else:
            require(digest(slow) != digest(initial["weights"]), "Teacher reset to student")
    if not demos:
        live = out/"arms"/arm
        R.exact(np.load(live/"weights/0.npy", allow_pickle=False), initial["weights"], "student transfer")
        if slow is not None:
            R.exact(teacher(live, 0), slow, "teacher transfer")
    return initial, slow, PRACTICE if demos else digest(path.read_bytes())


def snapshots(folder, demos):
    guided = folder.name != "Control"
    ticks = (0, *OPTIMIZER) if demos else OPTIMIZER
    for sub, pattern, files in (("weights", "*.npy", {f"{t}.npy" for t in TICKS}),
                                ("", "state_*.json", {f"state_{t}.json" for t in TICKS}),
                                ("optimizer", "*.npz", {f"{t}.npz" for t in ticks}),
                                ("teacher", "*.npy", {f"{t}.npy" for t in SAVES} if guided else set())):
        require({p.name for p in (folder/sub).glob(pattern)} == files, "Wrong snapshot schedule")
    require((folder/"pulse.npz").exists() == guided, "Wrong pulse snapshot")
    ages = {}
    for t in (*ticks, PULSE) if guided else ticks:
        path = folder/"pulse.npz" if t == PULSE else folder/f"optimizer/{t}.npz"
        saved = state(path, t if demos else END+t)
        ages[t] = {k: digest(saved[k]) for k in KEYS}
    students = {t: v["weights"] for t, v in ages.items()}
    for t in TICKS:
        w = np.load(folder/f"weights/{t}.npy", allow_pickle=False)
        sha = digest(prior.array(w, (WIDTH,), np.float32, "predictor"))
        require(read_json(folder/f"state_{t}.json") == dict(tick=t, sha256=sha), "Changed student marker")
        require(students.setdefault(t, sha) == sha, "Adam snapshot disagrees with predictor")
    require(len(set(students.values())) == len(students), "Repeated student snapshots")
    if guided:
        slow = {t: digest(teacher(folder, t)) for t in SAVES}
        require(len(set(slow.values())) == len(SAVES), "Stalled teacher")
        require(all(v != students[t] for t, v in slow.items() if t or not demos), "Teacher copied student")
    return ages[1]


def records(folder, demo_hits, signals, gpu):
    with np.load(folder/"stream.npz", allow_pickle=False) as src:
        data = dict(src)
    hits = schedule(folder.name, data, demo_hits)
    base = {k: v for k, v in data.items() if k not in ("penalty", "teacher_loss")}
    if demo_hits is not None:
        require(set(base) == {"errors"}, "Wrong demonstration stream fields")
        errors = prior.array(data["errors"], (END, 3), np.float32, "demonstration errors")
        require(errors.min() >= 0 and errors[:, 1:].max() <= 1 and
                (errors[:, 1]+1.e-8 >= errors[:, 2]/2).all(), "Invalid demonstration losses")
    elif not gpu:
        stream(base, "Explorer", signals)
    print(folder.name, "verified", len(hits), "decisions,", hits.sum(), "hits.", flush=True)
    return data


@torch.no_grad()
def advance(w, m, v, g, clock, rate):
    """Eager dense Adam, including bias correction from the first demonstration."""
    n = torch.full_like(w, clock, dtype=torch.int32)
    m1 = torch.lerp(m, g, .1)
    v1 = torch.addcmul(v*.999, g, g, value=.001)
    mean = m1 / -torch.expm1(n*math.log(.9))
    variance = v1 / -torch.expm1(n*math.log(.999))
    return w - rate*mean/(variance.sqrt()+1.e-8), m1, v1


def check_demo(codec, net, weights, frames, errors):
    torch.nn.utils.vector_to_parameters(weights, net.parameters())
    past, target = codec.codes(frames[:, :24]), frames[:, 24:]
    code = past[:, -1:] + net.ahead_block(past)
    latent = (code-codec.codes(target)).square().mean()
    error = (codec.paint(code)-target.float()/255).square()
    actual = torch.stack((latent, error.mean(), error[:, 4:].mean()))
    R.exact(actual.detach().cpu().numpy(), errors, "demonstration losses")


def replay(folder, codec, net, teacher_net, initial, slow, data, windows, signals, table):
    """Recalculate samples from the observed pixels without calling any training routine."""
    demos = windows is not None
    base, rate = (0, LR) if demos else (END, RATE)

    def snapshot(t):
        path = folder/"pulse.npz" if t == PULSE else folder/f"optimizer/{t}.npz"
        return state(path, base+t)

    def observe(t, w, ref):
        if demos:
            frames = torch.from_numpy(windows[t][None]).cuda().float()
            check_demo(codec, net, w, frames, data["errors"][t-1])
        else:
            clip = window(t, table, data["before"], data["after"], data["reset"],
                          None, data["actions"], signals)
            frames = torch.from_numpy(clip[None]).cuda()
            check_prediction(codec, net, w, frames, data["squares"][t-1], data["errors"][t-1])
        if ref is None:
            losses, grad = prior.gradient(codec, net, w, frames)
            R.exact(losses, data["errors"][t-1, :2], "control losses")
            return torch.from_numpy(grad).cuda()
        gap, grad = gradient(codec, net, teacher_net, w, ref, frames, data["penalty"][t-1])
        R.exact(gap, data["teacher_loss"][t-1], "teacher losses")
        return grad

    def step(t, values, ref):
        grad = observe(t, values[0], ref)
        result = advance(*values, grad, base+t, rate)
        if ref is not None:
            ref = torch.lerp(ref, result[0], MIX)
        if t in (1, END) or (t == PULSE and ref is not None):
            saved = snapshot(t)
            for name, tensor in zip(KEYS, result, strict=True):
                R.exact(tensor.cpu().numpy(), saved[name], f"Adam {name} at {t}")
            if ref is not None:
                R.exact(ref.cpu().numpy(), teacher(folder, t), f"teacher at {t}")
            if t in (1, END):
                old = initial if t == 1 else snapshot(t-1)
                errors = R.adam(old, saved, grad.cpu().numpy(), rate)
                print(folder.name, t, "float64 Adam maximum errors", errors, flush=True)
        return result, ref

    def tensors(saved):
        return tuple(torch.from_numpy(saved[k]).cuda() for k in KEYS)

    def reference(t):
        return None if slow is None else torch.from_numpy(teacher(folder, t)).cuda()

    values, ref = tensors(initial), None if slow is None else torch.from_numpy(slow).cuda()
    for t in range(1, PULSE+1):
        values, ref = step(t, values, ref)
    observe(PULSE+1, values[0], ref)
    for t in TICKS[1:-1]:
        weights = np.load(folder/f"weights/{t}.npy", allow_pickle=False)
        observe(t+1, torch.from_numpy(weights).cuda(), reference(t))
    step(END, tensors(snapshot(END-1)), reference(END-1))
    print(folder.name, "matched first", PULSE, "updates, sampled predictions and final update.", flush=True)


def run(out, practice, vision, phase, gpu):
    demos = phase == "demos"
    if gpu:
        torch.use_deterministic_algorithms(True)
        require("3090" in torch.cuda.get_device_name(), "Use the original training card")
    codec, net = V.initial(vision, "cuda" if gpu else "cpu")
    vector = torch.nn.utils.parameters_to_vector(net.parameters()).detach().cpu().numpy()
    require(digest(vector) == RANDOM, "Changed random seed or model")
    if gpu:
        teacher_net = copy.deepcopy(net).requires_grad_(False)
        net.requires_grad_(True)
        frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    hashes, hits, windows = demonstrations(practice) if demos else ({}, None, None)
    signals = None if demos else lights(END)
    table = Table() if gpu and not demos else None
    for arm in ARMS:
        folder = out/("demos" if demos else "arms")/arm
        initial, slow, parent = starts(out, arm, demos)
        settings(folder, demos, parent, hashes)
        data = records(folder, hits, signals, gpu)
        if gpu:
            replay(folder, codec, net, teacher_net, initial, slow, data, windows, signals, table)
            V.check_base(codec, frozen)
        else:
            first = snapshots(folder, demos)
            if demos:
                if arm == "Control":
                    control, errors = first, data["errors"][0].copy()
                else:
                    require(first == control, "Different first Adam update")
                    R.exact(data["errors"][0], errors, "first demonstration losses")
                if arm == "Mean":
                    teacher1, gaps = digest(teacher(folder, 1)), data["teacher_loss"][0].copy()
                elif arm in ("Ramp", "Reward"):
                    require(teacher1 == digest(teacher(folder, 1)), "Different first teacher update")
                    R.exact(data["teacher_loss"][0], gaps, "initial disagreement")
        del data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "practice", "vision"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--phase", choices=("demos", "play"), required=True)
    parser.add_argument("--gpu", action="store_true")
    run(**vars(parser.parse_args()))
