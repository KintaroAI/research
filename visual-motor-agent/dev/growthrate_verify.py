"""Task 00430. Independently check inherited and added parameters across both switches."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import deepgrowth_verify as D
from command_verify import R, V, prior, read_json, require

GROWTH = "fc2c952b5907024e557c7109753156d47336454ca4ba6f9c8374b8cebc9b9ad7"
OLD_RATES = {"Frozen": 0., "Tenth": 3.e-6, "Hundredth": 3.e-7}
RATE = 3.e-5


def trace(folder, n=200000):
    if folder.name != "Frozen":
        return D.trace(folder, n, D.NEW)
    rows = np.load(folder/"trace.npy", allow_pickle=False)
    prior.array(rows, (n, 6), np.float32, "trace")
    require((rows[:, :2] >= 0).all() and (rows[:, 2] == D.NEW-D.OLD).all() and
            rows[0, 3] == 0 and (rows[1:, 3] == D.NEW-D.OLD).all() and not rows[:, 4:].any(),
            "Incorrect frozen update trace")
    return rows


def records(folder, motion, start):
    arm = folder.name
    card = "3090" if arm == "Tenth" else "4090"
    expected = dict(arm=arm, motion=motion, parent=D.PARENT, growth=GROWTH,
                    vision=V.shared_vision.SHA256, device=torch.cuda.get_device_name(0),
                    lr=RATE, width=D.NEW, seed=D.SEED, ticks=list(D.TICKS))
    info = read_json(folder/"info.json")
    require(card in info["device"] and all(info[k] == v for k, v in expected.items())
            and np.float32(info["old_lr"]) == np.float32(OLD_RATES[arm]),
            "Different training setup")
    for name, suffix, ticks in (("weights", "npy", D.TICKS), ("adam", "npz", (1, 100000, 200000)),
                                ("audit", "npz", (100001,))):
        require({p.stem for p in (folder/name).glob(f"*.{suffix}")} == set(map(str, ticks)),
                "Unexpected checkpoints in "+name)
    for t in D.TICKS:
        w = D.weight(folder, t)
        if t == 0:
            R.exact(w, start["weights"], "seeded initialization")
        elif arm == "Frozen":
            prior.unchanged(start, {"weights": w}, start["mask"], ("weights",))
    return trace(folder)


def state(folder, t, start):
    # Snapshots record vectors and moments. Derive clocks and masks from the checked schedule.
    row = D.snapshot(folder, t)
    if folder.name == "Frozen":
        old = start["mask"]
        row["steps"][old] = 100000
        row["mask"][old] = False
        prior.unchanged(start, row, old, ("weights", "m", "v", "steps"))
    return row


def groups(arm, before, after, gradient):
    """Use disjoint coordinate sets, including the trailing original final normalization."""
    old = D.clocks(0) > 0
    active = ~old if arm == "Frozen" else np.ones_like(old)
    R.exact(after["mask"], active, "rate mask")
    errors = {}
    for key, selection, rate in (("inherited", old, OLD_RATES[arm]), ("added", ~old, RATE)):
        if not rate:
            prior.unchanged(before, after, selection, ("weights", "m", "v", "steps"))
            continue
        left, right = ({k: v[selection] for k, v in state.items()} for state in (before, after))
        errors[key] = R.adam(left, right, gradient[selection], rate)
    return errors


def replay(arm, before, after, clip, row, codec, net):
    device = next(net.parameters()).device
    w = torch.from_numpy(before["weights"]).to(device)
    frames = torch.from_numpy(clip[None]).to(device)
    if arm == "Frozen":
        # Match the derivative boundary: all twelve blocks predict, only the new six train.
        torch.nn.utils.vector_to_parameters(w, net.parameters())
        net.requires_grad_(False)
        trainable = net.blocks[6:].requires_grad_(True)
        path = SimpleNamespace(parameters=trainable.parameters, ahead_block=net.ahead_block)
        span = slice(D.OLD-D.TAIL, D.NEW-D.TAIL)
        losses, added = prior.gradient(codec, path, w[span], frames)
        gradient = np.zeros(D.NEW, dtype=np.float32)
        gradient[span] = added
    else:
        losses, gradient = prior.gradient(codec, net, w, frames)
    R.exact(losses, row[:2], "replayed losses")
    return groups(arm, before, after, gradient)


def run(out, parent, growth, vision, million, arm):
    torch.use_deterministic_algorithms(True)
    files = R.manifest(parent, D.PARENT)
    previous = R.manifest(growth, GROWTH)

    def source(name):
        return R.verified(parent, files, name)

    info = read_json(source("Ordinary/info.json"))
    clips = D.windows(source, million, info)
    codec, net = V.initial(vision, "cuda")
    frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    blocks = D.added(net)
    start = D.initial(parent, source, blocks)
    ref = R.verified(growth, previous, "Grown/weights/0.npy")
    R.exact(start["weights"], np.load(ref, allow_pickle=False), "vm414 initializer")
    folder = out/arm
    rows = records(folder, info["motion"], start)
    net.blocks.extend(blocks.cuda())
    net.requires_grad_(True)
    for t in (1, 100001):
        before = start if t == 1 else state(folder, t-1, start)
        after = state(folder, t, start)
        errors = replay(arm, before, after, clips[t], rows[t-1], codec, net)
        print(arm, t, "matched losses and separate Adam rates. Max errors", errors, flush=True)
    state(folder, 200000, start)
    V.check_base(codec, frozen)
    print(arm, "verified 18 predictors, four moment snapshots, 200000 trace rows,",
          "vm414 initialization and both original motion boundaries.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "parent", "growth", "vision", "million"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--arm", choices=OLD_RATES, required=True)
    run(**vars(parser.parse_args()))
