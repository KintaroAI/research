"""Task 00450. Independently verify depth insertion and continuous demonstration learning."""
import argparse
from copy import deepcopy
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

import cursorblock_check as block
from cursorblock_audit import Table, window
from cursorblock_verify import R, V, digest, prior, read_json, require
import cursorcold_verify as cold
from cursorfork_verify import PARENT, load
import cursorpractice_audit as practice
from cursorstretch_examples import batch
from cursorstretch_verify import demo_history
from cursorteach_verify import MIX, gradient, teacher
from deepgrowth_scores import identical
from deepgrowth_verify import NEW, OLD, TAIL, added, combine, weight
import square_check

START, END = 500000, 1000000
TICKS = (START, 500500, 503000, 506000, 512000, 525000, 550000, 575000,
         *range(600000, END+1, 50000))
PULSE = START+20
AUDIT = (START, START+1, PULSE, 550000, 750000, END-1, END)
SAVED = sorted(set(TICKS) | set(AUDIT))
SAMPLES = sorted({*range(START+1, PULSE+2), *(t+1 for t in TICKS[:-1]), END})


def windows(rows, tiles, signals, ticks):
    """Compare independently drawn histories with packed examples on either side of chunk cuts."""
    history = demo_history(rows, tiles)
    table = Table()
    clips = {}
    for t in ticks:
        clip = window(t, table, history["before"], history["after"], history["reset"],
                      None, history["actions"], signals)
        bank, ids = batch(rows, tiles, signals, t-1, t)
        R.exact(bank[ids[0]], clip.astype(np.uint8), f"demonstration window at {t}")
        clips[t] = clip
    return clips


def demonstrations(out, source):
    """Check the two seeds for the game, the independent lighting seed and the episode boundary."""
    with np.load(out/"demos.npz", allow_pickle=False) as d:
        require(set(d.files) == {"teach", "blocks"}, "Unexpected demonstration fields")
        rows = prior.array(d["teach"], (END, 4), np.uint8, "demonstrations")
        tiles = prior.array(d["blocks"], (END, 2), np.uint8, "obstacles")
    starts, legal = practice.C.trials()
    practice.C.check_layouts(starts)
    practice.C.demonstration(rows, 42202, starts, legal)
    R.exact(tiles, practice.blocks(rows), "seeded placements")
    signals = practice.S.lights(END)
    with np.load(source("demos.npz"), allow_pickle=False) as old:
        R.exact(rows[:START], old["teach"], "old demonstrations")
        R.exact(tiles[:START], old["blocks"], "old placements")
    original = read_json(source("demos/Ramp/info.json"))
    arrays = dict(teach=rows, blocks=tiles, lights=signals)
    for name, x in arrays.items():
        require(original[name] == digest(x[:START]), "Changed original "+name)
    hits = rows[:, 0] == rows[:, 1]
    require(hits[:START].sum() == 113526 and hits[START:].sum() == 113366 and
            not rows[START, 3], "Unexpected clicks or reset at growth")
    clips = windows(rows, tiles, signals, SAMPLES)
    print("Reconstructed", END, "demonstrations, including the original", START,
          "boards and lights. Sampled", len(clips), "windows.", flush=True)
    return {k: digest(x) for k, x in arrays.items()}, hits[START:], clips


def settings(folder, hashes):
    info = read_json(folder/"info.json")
    expected = dict(number=435, arm="Ramp", parent=PARENT, vision=V.shared_vision.SHA256,
                    ticks=list(TICKS), updates=END-START, clock=END, new_clock=END-START,
                    seed=23301, growth_seed=42901, demo_seed=42202, light_seed=42601,
                    block_seed=43801, lr=cold.LR, teacher_rate=MIX, penalty=cold.MEAN,
                    width=NEW, **hashes)
    require("3090" in info.pop("device") and info == expected, "Wrong practice settings")


def losses(folder, hits):
    data = load(folder/"stream.npz")
    require(set(data) == {"errors", "penalty", "teacher_loss"}, "Wrong practice stream fields")
    # Ramp reached its fixed value long before the continuation.
    cold.schedule("Mean", data, hits)
    e = prior.array(data["errors"], (END-START, 3), np.float32, "practice losses")
    require(e.min() >= 0 and e[:, 1:].max() <= 1 and
            (e[:, 1]+1.e-8 >= e[:, 2]/2).all(), "Invalid demonstration losses")
    return data


def clocks(t):
    """Old parameters include the final normalization after the six inserted blocks."""
    require(START <= t <= END, "Unexpected optimizer age")
    return combine(np.full(OLD, t, np.int32), np.full(NEW-OLD, t-START, np.int32))


def state(folder, t):
    fields = load(folder/f"optimizer/{t}.npz")
    require(set(fields) == {*cold.KEYS, "steps"}, "Wrong Adam fields")
    for k in cold.KEYS:
        prior.array(fields[k], (NEW,), np.float32, k)
    require(fields["v"].min() >= 0, "Negative Adam second moment")
    R.exact(fields["steps"], clocks(t), f"old and new Adam ages at {t}")
    return dict(fields, mask=np.ones(NEW, bool))


def slow(folder, t):
    w = np.load(folder/f"teacher/{t}.npy", allow_pickle=False)
    return prior.array(w, (NEW,), np.float32, "teacher")


def insertion(parent, source, folder, blocks):
    old = cold.state(source(f"demos/Ramp/optimizer/{START}.npz"), START)
    archived = np.load(source(f"demos/Ramp/weights/{START}.npy"), allow_pickle=False)
    R.exact(old["weights"], archived, "parent predictor")
    source(f"demos/Ramp/teacher/{START}.npy")
    ref = teacher(parent/"demos"/"Ramp", START)
    R.exact(ref, np.load(source("arms/Ramp/teacher/0.npy"), allow_pickle=False), "old teacher handoff")
    require(digest(ref) != digest(archived), "Teacher reset at growth")
    fresh = parameters_to_vector(blocks.parameters()).detach().cpu().numpy()
    initial = state(folder, START)
    for k in cold.KEYS:
        middle = fresh if k == "weights" else np.zeros_like(fresh)
        R.exact(initial[k], combine(old[k], middle), "inserted "+k)
    R.exact(initial["weights"], weight(folder, START), "initial predictor")
    R.exact(slow(folder, START), combine(ref, fresh), "teacher insertion")
    print("Verified inherited student, moving teacher, all moments and both Adam ages.", flush=True)
    return initial, archived, ref


def movement(before, first, final, blocks):
    """At step one the internal gradient must vanish. Later, all six blocks must move."""
    start = OLD-TAIL
    counts = []
    for i, layer in enumerate(blocks):
        changed = 0
        for name, p in layer.named_parameters():
            sl = slice(start, start+p.numel())
            start = sl.stop
            if name.startswith(("proj.", "mlp.2.")):
                require(all(first[k][sl].any() for k in cold.KEYS), f"Unchanged exit {i} {name}")
            else:
                for k in cold.KEYS:
                    R.exact(first[k][sl], before[k][sl], "initial internal "+name)
            moved = int(np.count_nonzero(final[sl] != before["weights"][sl]))
            require(moved > 0, f"Unchanged final parameter {i} {name}")
            changed += moved
        counts.append(changed)
    require(start == NEW-TAIL and len(counts) == 6, "Wrong block span")
    return counts


def snapshots(folder, initial, blocks):
    for sub, pattern, names in (("weights", "*.npy", {f"{t}.npy" for t in TICKS}),
                                ("", "state_*.json", {f"state_{t}.json" for t in TICKS}),
                                ("optimizer", "*.npz", {f"{t}.npz" for t in AUDIT}),
                                ("teacher", "*.npy", {f"{t}.npy" for t in SAVED})):
        require({p.name for p in (folder/sub).glob(pattern)} == names, "Wrong checkpoint schedule")
    students, teachers = {}, {}
    for t in SAVED:
        if t in TICKS:
            students[t] = digest(weight(folder, t))
        if t in AUDIT:
            sha = digest(state(folder, t)["weights"])
            require(students.setdefault(t, sha) == sha, "Different archived student and Adam state")
        teachers[t] = digest(slow(folder, t))
        require(teachers[t] != students[t], "Teacher copied the student")
    require(all(len(set(x.values())) == len(SAVED) for x in (students, teachers)),
            "Repeated teacher or student snapshot")
    counts = movement(initial, state(folder, START+1), weight(folder, END), blocks)
    print("Checked clocks at", list(AUDIT), "and changed weights per inserted block", counts, flush=True)


def forecasts(out, source):
    """Recount commanded paths from every open test and check both initial handoffs."""
    starts, images, standard, obstacle = block._fixtures()
    checks = ((out/"demos/Ramp/forecasts", TICKS, "demos/Ramp/forecasts", START),
              (out/"teachers/Ramp", (START, END), "teachers/Ramp", 0))
    for folder, ticks, before, age in checks:
        require({p.name for p in folder.glob("*.npz")} ==
                {f"{s}{t}.npz" for s in ("", "block_") for t in ticks}, "Wrong open test schedule")
        for t in ticks:
            for prefix in ("", "block_"):
                data = load(folder/f"{prefix}{t}.npz")
                if t == START:
                    identical(load(source(f"{before}/{prefix}{age}.npz")), data)
                if prefix:
                    block.recount_blocks(data, images, obstacle)
                else:
                    square_check.recount(data, starts, images, standard)
    print("Matched both archived initial forecasts and reconstructed all open trajectories.", flush=True)


@torch.inference_mode()
def cpu_samples(folder, codec, original, net, old, ref, clips, data):
    """Check identity on real inputs and recalculate losses at the sampled checkpoints."""
    def predict(model, vector, history):
        vector_to_parameters(torch.from_numpy(vector), model.parameters())
        latent = history[:, -1:] + model.ahead_block(history)
        return latent, codec.paint(latent)

    sample = torch.from_numpy(np.stack([clips[t] for t in (START+1, START+2, PULSE, END)]))
    history = codec.codes(sample[:, :24])
    for a, b in ((old, weight(folder, START)), (ref, slow(folder, START))):
        expected = predict(original, a, history)
        actual = predict(net, b, history)
        for left, right in zip(expected, actual, strict=True):
            R.exact(left.numpy(), right.numpy(), "CPU identity before and after growth")
    maximum = 0.
    for t in SAVED[:-1]:
        i = t-START
        if t+1 not in clips:
            continue
        student = weight(folder, t) if t in TICKS else state(folder, t)["weights"]
        frames = torch.from_numpy(clips[t+1][None])
        history = codec.codes(frames[:, :24])
        target = frames[:, 24:]
        z, pixels = predict(net, student, history)
        teacher_z, teacher_pixels = predict(net, slow(folder, t), history)
        error = (pixels-target/255).square()
        expected = torch.stack(((z-codec.codes(target)).square().mean(), error.mean(),
                                error[:, 4:].mean(), (z-teacher_z).square().mean(),
                                (pixels-teacher_pixels).square().mean())).numpy()
        logged = np.r_[data["errors"][i], data["teacher_loss"][i]]
        # Allow ordinary CPU/GPU rounding here. The GPU replay below requires exact agreement.
        np.testing.assert_allclose(expected, logged, atol=1.e-5, rtol=.01, err_msg=f"CPU losses {t+1}")
        maximum = max(maximum, float(np.abs(expected-logged).max()))
    print("Exact CPU identity for student and teacher. Maximum sampled loss difference", maximum, flush=True)


def advance(w, m, v, g, age):
    """One dense update using an explicit vector of post-update ages."""
    mean = torch.lerp(m, g, .1)
    variance = torch.addcmul(v*.999, g, g, value=.001)
    corrected = mean / -torch.expm1(age*math.log(.9))
    second = variance / -torch.expm1(age*math.log(.999))
    updated = w - cold.LR*corrected/(second.sqrt()+1.e-8)
    return updated, mean, variance


def replay(folder, codec, net, initial, data, clips):
    """Recompute the first twenty updates, subsequent sampled losses, and the final update."""
    teacher_net = deepcopy(net).requires_grad_(False)
    net.requires_grad_(True)

    def tensors(values):
        return tuple(torch.from_numpy(values[k]).cuda() for k in cold.KEYS)

    def reference(t):
        return torch.from_numpy(slow(folder, t)).cuda()

    def observe(t, w, ref):
        i = t-START-1
        frames = torch.from_numpy(clips[t][None]).cuda()
        cold.check_demo(codec, net, w, frames, data["errors"][i])
        gap, g = gradient(codec, net, teacher_net, w, ref, frames, data["penalty"][i])
        R.exact(gap, data["teacher_loss"][i], f"teacher losses at {t}")
        return g

    def step(t, current, ref, age):
        g = observe(t, current[0], ref)
        result = advance(*current, g, age)
        ref = torch.lerp(ref, result[0], MIX)
        if t in (START+1, PULSE, END):
            saved = state(folder, t)
            for key, value in zip(cold.KEYS, result, strict=True):
                R.exact(value.cpu().numpy(), saved[key], f"Adam {key} at {t}")
            R.exact(ref.cpu().numpy(), slow(folder, t), f"teacher at {t}")
            if t in (START+1, END):
                old = initial if t == START+1 else state(folder, t-1)
                errors = R.adam(old, saved, g.cpu().numpy(), cold.LR)
                print(t, "float64 Adam maximum differences", errors, flush=True)
        return result, ref

    current, ref = tensors(initial), reference(START)
    ages = torch.from_numpy(initial["steps"]).cuda()
    for t in range(START+1, PULSE+1):
        current, ref = step(t, current, ref, ages+(t-START))
    observe(PULSE+1, current[0], ref)
    for t in TICKS[1:-1]:
        observe(t+1, torch.from_numpy(weight(folder, t)).cuda(), reference(t))
    step(END, tensors(state(folder, END-1)), reference(END-1), ages+(END-START))
    print("Verified", len(clips), "sampled predictions and losses. Matched first 20 and final updates.",
          flush=True)


def run(out, parent, vision, gpu):
    files = R.manifest(parent, PARENT)

    def source(name):
        return R.verified(parent, files, name)

    folder = out/"demos/Ramp"
    hashes, hits, clips = demonstrations(out, source)
    settings(folder, hashes)
    data = losses(folder, hits)
    if gpu:
        torch.use_deterministic_algorithms(True)
        require("3090" in torch.cuda.get_device_name(), "Use the original training card")
    device = "cuda" if gpu else "cpu"
    codec, net = V.initial(vision, device)
    fixed = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    blocks = added(net)
    initial, old, ref = insertion(parent, source, folder, blocks)
    if not gpu:
        original = deepcopy(net)
        snapshots(folder, initial, blocks)
    net.blocks.extend(blocks.to(device))
    net.eval().requires_grad_(False)
    if gpu:
        replay(folder, codec, net, initial, data, clips)
    else:
        cpu_samples(folder, codec, original, net, old, ref, clips, data)
        forecasts(out, source)
    V.check_base(codec, fixed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--gpu", action="store_true")
    run(**vars(parser.parse_args()))
