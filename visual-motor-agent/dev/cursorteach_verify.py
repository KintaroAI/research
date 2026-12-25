"""Task 00444. Independently rebuild the live game and audit student and teacher updates."""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch

from cursorblock_audit import Table, state, window
from cursorblock_verify import END, OPTIMIZER, R, TICKS, V, WIDTH, digest, lights, prior, read_json, require, stream
from cursorboost_verify import PRACTICE, PULSE, advance
from cursortrace_verify import snapshots
from selfplay_verify import LEFT

ARMS = ("Frozen", "Slow", "Reward")
SAVES = sorted({*TICKS, *OPTIMIZER, PULSE})
RATE = 3.e-6
MIX = 1.e-4


def schedule(arm, data):
    """Recompute every coefficient using the last four decisions, including this one."""
    require(arm in ARMS, "Unknown teacher")
    cursor, goal, _ = data["before"].T
    hits = (data["actions"] == b"C") & (cursor == goal)
    R.exact(hits, goal != data["after"][:, 1], "target refresh")
    indices = np.arange(len(hits))
    last = np.maximum.accumulate(np.where(hits, indices, -4))
    expected = np.where((indices-last < 4) & (arm == "Reward"), .1, 1.).astype(np.float32)
    R.exact(data["penalty"], expected, arm+" penalty")
    losses = prior.array(data["teacher_loss"], (len(hits), 2), np.float32, "teacher losses")
    require(losses.min() >= 0 and losses[:, 1].max() <= 1, "Invalid teacher disagreement")
    # Identical weights, different gradient tracking. On this card the first
    # training vs inference MSEs are about 4.5e-16 and 3.3e-11. The GPU audit
    # checks both errors exactly and compares the two inference paths directly.
    require(losses[0, 0] <= 1.e-14 and losses[0, 1] <= 1.e-10, "Excessive initial disagreement")
    return hits


def teacher(folder, t):
    vector = np.load(folder/"teacher"/f"{t}.npy", allow_pickle=False)
    return prior.array(vector, (WIDTH,), np.float32, f"teacher at {t}")


def verify(folder, initial, data, signals):
    """Replay every greedy action, reset and board from the predicted command patches."""
    records = {k: v for k, v in data.items() if k not in ("penalty", "teacher_loss")}
    stream(records, "Explorer", signals)
    saved = snapshots(folder, initial)
    require({f.name for f in (folder/"teacher").glob("*.npy")} == {f"{t}.npy" for t in SAVES},
            "Wrong teacher checkpoint schedule")
    teachers = {}
    for t in SAVES:
        vector = teacher(folder, t)
        teachers[t] = digest(vector)
        if t == 0 or folder.name == "Frozen":
            R.exact(vector, initial["weights"], f"{folder.name} teacher at {t}")
        elif t in saved:
            require(teachers[t] != saved[t]["weights"], "Teacher copied the student")
    if folder.name != "Frozen":
        require(len(set(teachers.values())) == len(SAVES), "Stopped tracking student")
    print(folder.name, "verified", END, "decisions,", len(saved), "optimizer states and",
          len(teachers), "teacher snapshots.", flush=True)
    return saved[1], teachers[1]


def same_prefix(current, reference, n):
    for key in reference:
        R.exact(current[key][:n], reference[key][:n], "prefix "+key)


def check_prediction(codec, net, weights, frames, observed, errors, initial_teacher=None):
    """Actions come from inference. Logged training errors use a separate forward with gradients."""
    torch.nn.utils.vector_to_parameters(weights, net.parameters())
    history = codec.codes(frames[:, :24])
    targets = frames[:, 24:]
    with torch.no_grad():
        code = history[:, -1:] + net.ahead_block(history)
        pixels = codec.paint(code)
        patches = torch.stack([pixels[0, :4, 4:12, x:x+8] for x in LEFT], dim=1)
        R.exact(patches.cpu().numpy(), observed, "pre-action command squares")
        if initial_teacher is not None:
            other = history[:, -1:] + initial_teacher.ahead_block(history)
            # no_grad suppresses recording, but the kernel may still depend on the
            # parameter flags. Compare both networks under both flag settings.
            require(all(p.requires_grad for p in net.parameters()) and
                    not any(p.requires_grad for p in initial_teacher.parameters()), "Wrong initial flags")
            try:
                net.requires_grad_(False)
                initial_teacher.requires_grad_(True)
                fixed = history[:, -1:] + net.ahead_block(history)
                trainable = history[:, -1:] + initial_teacher.ahead_block(history)
                for a, b in ((fixed, other), (trainable, code)):
                    R.exact(a.cpu().numpy(), b.cpu().numpy(), "initial inference latent")
                    R.exact(codec.paint(a).cpu().numpy(), codec.paint(b).cpu().numpy(),
                            "initial inference pixels")
            finally:
                net.requires_grad_(True)
                initial_teacher.requires_grad_(False)
            print("Student and teacher match exactly on first history under both matched flags.", flush=True)
    predicted = history[:, -1:] + net.ahead_block(history)
    error = (codec.paint(predicted)-targets.float()/255).square()
    latent = (predicted-codec.codes(targets)).square().mean()
    actual = torch.stack((latent, error.mean(), error[:, 4:].mean()))
    R.exact(actual.detach().cpu().numpy(), errors, "training losses")


def gradient(codec, net, teacher_net, weights, slow, frames, coefficient):
    """Use the same history for both forecasts. Differentiate only the student."""
    torch.nn.utils.vector_to_parameters(weights, net.parameters())
    torch.nn.utils.vector_to_parameters(slow, teacher_net.parameters())
    past = codec.codes(frames[:, :24])
    targets = frames[:, 24:]
    with torch.no_grad():
        reference = past[:, -1:] + teacher_net.ahead_block(past)
        pixels = codec.paint(reference)
    student = past[:, -1:] + net.ahead_block(past)
    painted = codec.paint(student)
    task = (student-codec.codes(targets)).square().mean() + (painted-targets.float()/255).square().mean()
    latent = (student-reference).square().mean()
    pixel = (painted-pixels).square().mean()
    loss = task + float(coefficient)*(latent+pixel)
    parts = torch.autograd.grad(loss, tuple(net.parameters()))
    grad = torch.nn.utils.parameters_to_vector(parts)
    require(bool(torch.isfinite(grad).all()), "Nonfinite student gradient")
    return torch.stack((latent, pixel)).detach().cpu().numpy(), grad


def replay(folder, codec, net, teacher_net, initial, data, signals, table):
    """Use eager Adam and the updated student at each step, outside the training graph."""
    keys = ("weights", "m", "v")
    arm = folder.name

    def snapshot(t):
        name = "pulse.npz" if t == PULSE else f"optimizer/{t}.npz"
        return state(folder/name, END+t)

    def tensors(saved):
        return tuple(torch.from_numpy(saved[k]).cuda() for k in keys)

    def observe(t, weights, slow):
        clip = window(t, table, data["before"], data["after"], data["reset"],
                      None, data["actions"], signals)
        frames = torch.from_numpy(clip[None]).cuda()
        check_prediction(codec, net, weights, frames, data["squares"][t-1], data["errors"][t-1],
                         teacher_net if t == 1 else None)
        gap, grad = gradient(codec, net, teacher_net, weights, slow, frames, data["penalty"][t-1])
        R.exact(gap, data["teacher_loss"][t-1], f"{arm} teacher losses at {t}")
        return grad

    def step(t, values, slow):
        grad = observe(t, values[0], slow)
        values = advance(*values, grad, RATE)
        if arm != "Frozen":
            slow = torch.lerp(slow, values[0], MIX)
        if t in (1, PULSE, END):
            saved = snapshot(t)
            for k, x in zip(keys, values, strict=True):
                R.exact(x.cpu().numpy(), saved[k], f"{arm} Adam {k} at {t}")
            R.exact(slow.cpu().numpy(), teacher(folder, t), f"{arm} teacher at {t}")
            if t != PULSE:
                before = initial if t == 1 else snapshot(t-1)
                errors = R.adam(before, saved, grad.cpu().numpy(), RATE)
                print(arm, t, "float64 Adam maximum errors", errors, flush=True)
        return values, slow

    values = tensors(initial)
    slow = torch.from_numpy(teacher(folder, 0)).cuda()
    torch.nn.utils.vector_to_parameters(slow, teacher_net.parameters())
    for t in range(1, PULSE+1):
        values, slow = step(t, values, slow)
    print(arm, "matched first", PULSE, "student and teacher updates.", flush=True)
    for t in TICKS:
        if PULSE < t < END-1:
            weights = np.load(folder/f"weights/{t}.npy", allow_pickle=False)
            observe(t+1, torch.from_numpy(weights).cuda(), torch.from_numpy(teacher(folder, t)).cuda())
    step(END, tensors(snapshot(END-1)), torch.from_numpy(teacher(folder, END-1)).cuda())
    print(arm, "verified sampled forecasts, disagreement and final update.", flush=True)


def run(out, practice, gpu, vision):
    files = R.manifest(practice, PRACTICE)
    key = "practice/optimizer/100000.npz"
    R.verified(practice, files, key)
    initial = V.optimizer(practice/"practice", END)
    parent = R.verified(practice, files, "practice/weights/100000.npy")
    R.exact(initial["weights"], np.load(parent, allow_pickle=False), "initial practice weights")
    explorer = R.verified(practice, files, "arms/Explorer/weights/0.npy")
    R.exact(initial["weights"], np.load(explorer, allow_pickle=False), "Explorer initialization")
    signals = lights(END)
    if gpu:
        torch.use_deterministic_algorithms(True)
        require("3090" in torch.cuda.get_device_name(), "Use the original training card")
        codec, net = V.initial(vision, "cuda")
        teacher_net = copy.deepcopy(net).requires_grad_(False)
        net.requires_grad_(True)
        frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
        table = Table()
    for arm in ARMS:
        folder = out/"arms"/arm
        info = read_json(folder/"info.json")
        expected = dict(number=429, arm=arm, parent=files[key], vision=V.shared_vision.SHA256,
                        ticks=list(TICKS), updates=END, clock=2*END, seed=43701, light_seed=43702,
                        lr=RATE, alpha=.18, half_life=4, teacher_rate=0. if arm == "Frozen" else MIX,
                        penalty=1., hit_penalty=.1 if arm == "Reward" else 1., length=4)
        require("3090" in info.pop("device") and info == expected, "Wrong settings for "+arm)
        R.exact(np.load(folder/"weights/0.npy", allow_pickle=False), initial["weights"], arm+" student")
        R.exact(teacher(folder, 0), initial["weights"], arm+" teacher")
        with np.load(folder/"stream.npz", allow_pickle=False) as live:
            data = dict(live)
        hits = schedule(arm, data)
        print(arm, int(hits.sum()), "hits and", int((data["penalty"] != 1).sum()),
              "updates with reduced penalty.", flush=True)
        if gpu:
            replay(folder, codec, net, teacher_net, initial, data, signals, table)
            V.check_base(codec, frozen)
        else:
            student, teacher1 = verify(folder, initial, data, signals)
            if arm == "Frozen":
                first = student
                prefix = {k: v[:1].copy() for k, v in data.items()}
            else:
                require(first == student, "Different first Adam update")
                same_prefix(data, prefix, 1)
            if arm == "Slow":
                teacher_start = teacher1
                hit = int(np.flatnonzero(hits)[0])+1
                common = {k: v[:hit].copy() for k, v in data.items() if k != "penalty"}
            elif arm == "Reward":
                require(teacher_start == teacher1, "Different first teacher update")
                same_prefix(data, common, hit)
                print("Slow and Reward identical through the first click at", hit, flush=True)
        del data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    for flag in ("out", "practice", "vision"):
        parser.add_argument("--"+flag, type=Path, required=flag != "vision")
    args = parser.parse_args()
    if args.gpu and args.vision is None:
        parser.error("--gpu requires --vision")
    run(**vars(args))
