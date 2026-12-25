"""Task 00444. Audit the fresh no-teacher Explorer on the same GPU as the students."""
import argparse
from pathlib import Path

import numpy as np
import torch

from cursorblock_audit import Table, state, window
from cursorblock_verify import (END, OPTIMIZER, R, TICKS, V, WIDTH, digest, lights, optimizer,
                                prior, read_json, require, stream)
from cursorboost_verify import PRACTICE, PULSE, advance
from cursorteach_verify import check_prediction

RATE = 3.e-6
KEYS = ("weights", "m", "v")


def settings(current, archived, parent):
    common = dict(arm="Explorer", parent=parent, vision=V.shared_vision.SHA256,
                  ticks=list(TICKS), updates=END, clock=2*END, seed=43701, light_seed=43702,
                  lr=RATE, alpha=.18, half_life=4)
    for config, number, card in ((current, 429, "3090"), (archived, 423, "4090")):
        device = config.get("device", "")
        require(card in device and config == dict(common, number=number, device=device),
                f"Wrong Explorer configuration for vm-{number:05}")


def checkpoints(folder, initial):
    for sub, pattern, expected in (("weights", "*.npy", {f"{t}.npy" for t in TICKS}),
                                   ("", "state_*.json", {f"state_{t}.json" for t in TICKS}),
                                   ("optimizer", "*.npz", {f"{t}.npz" for t in OPTIMIZER})):
        require({p.name for p in (folder/sub).glob(pattern)} == expected, "Wrong checkpoint schedule")
    require(not any((folder/k).exists() for k in ("teacher", "pulse.npz"))
            and not any(folder.glob("trace_*.npy")), "Extra training state on Control")
    states = {t: optimizer(folder/f"optimizer/{t}.npz", t) for t in OPTIMIZER}
    seen = set()
    for t in TICKS:
        weights = np.load(folder/f"weights/{t}.npy", allow_pickle=False)
        prior.array(weights, (WIDTH,), np.float32, "Control weights")
        if t == 0:
            R.exact(weights, initial["weights"], "Control start")
        sha = digest(weights)
        require(read_json(folder/f"state_{t}.json") == dict(tick=t, sha256=sha), "Wrong state marker")
        if t in states:
            require(states[t]["weights"] == sha, "Adam and predictor disagree")
        seen.add(sha)
    require(len(seen) == len(TICKS), "Repeated Control weights")


def difference(current, reference):
    """Report cross-device differences without demanding identical floating-point arithmetic."""
    require(current.shape == reference.shape and current.dtype == reference.dtype, "Mismatched arrays")
    baseline = reference.astype(np.float64)
    delta = current.astype(np.float64)-baseline
    require(np.isfinite(delta).all(), "Invalid comparison")
    norm = np.linalg.norm(baseline)
    return dict(changed=int(np.count_nonzero(delta)), maximum=float(np.max(np.abs(delta))),
                relative=float(np.linalg.norm(delta)/norm) if norm else None)


def paired(current, reference, *, frozen):
    """Prior to the first different executed command both models see identical worlds."""
    changed = np.flatnonzero(current["actions"] != reference["actions"])
    common = int(changed[0]) if changed.size else len(current["actions"])
    for key in ("before", "familiarity", "reset", "after", "repeated"):
        stop = common + int(key in ("before", "familiarity", "reset"))
        R.exact(current[key][:stop], reference[key][:stop], "shared "+key)
    if frozen:
        require(common > 0, "Different initial action on the same GPU")
        R.exact(current["proposed"][:1], reference["proposed"][:1], "first proposal")
    return common


def verify(folder, practice, files, initial, data, signals):
    stream(data, "Explorer", signals)
    frozen = folder.parent/"Frozen"
    checkpoints(folder, initial)
    R.exact(np.load(frozen/"weights/0.npy", allow_pickle=False), initial["weights"], "Frozen start")
    print("Verified all", END, "Control decisions and the starting weights.", flush=True)
    new = state(folder/"optimizer/1.npz", END+1)
    for name in ("Frozen", "archived Explorer"):
        def source(key):
            return frozen/key if name == "Frozen" else R.verified(practice, files, "arms/Explorer/"+key)

        with np.load(source("stream.npz"), allow_pickle=False) as peer:
            shared = paired(data, peer, frozen=name == "Frozen")
            print("Shared actions with", name, "before divergence", shared, flush=True)
            for key in ("squares", "errors"):
                print(key, "first decision vs", name, difference(data[key][0], peer[key][0]))
        old = state(source("optimizer/1.npz"), END+1)
        for key in KEYS:
            print(key, "first update vs", name, difference(new[key], old[key]), flush=True)


def replay(folder, initial, data, signals, vision):
    """Replay the first twenty updates in eager mode and check every saved boundary."""
    torch.use_deterministic_algorithms(True)
    require("3090" in torch.cuda.get_device_name(), "Use the Control training card")
    codec, net = V.initial(vision, "cuda")
    net.requires_grad_(True)
    frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    table = Table()

    def snapshot(t):
        return state(folder/f"optimizer/{t}.npz", END+t)

    def tensors(saved):
        return tuple(torch.from_numpy(saved[k]).cuda() for k in KEYS)

    def observe(t, weights):
        clip = window(t, table, data["before"], data["after"], data["reset"],
                      None, data["actions"], signals)
        frames = torch.from_numpy(clip[None]).cuda()
        check_prediction(codec, net, weights, frames, data["squares"][t-1], data["errors"][t-1])
        return frames

    def step(t, values):
        frames = observe(t, values[0])
        losses, grad = prior.gradient(codec, net, values[0], frames)
        R.exact(losses, data["errors"][t-1, :2], f"Control training losses at {t}")
        result = advance(*values, torch.from_numpy(grad).cuda(), RATE)
        if t in (1, END):
            before = initial if t == 1 else snapshot(END-1)
            after = snapshot(t)
            for k, x in zip(KEYS, result, strict=True):
                R.exact(x.cpu().numpy(), after[k], f"Control Adam {k} at {t}")
            print(t, "Control float64 Adam maximum errors", R.adam(before, after, grad, RATE), flush=True)
        return result

    values = tensors(initial)
    for t in range(1, PULSE+1):
        values = step(t, values)
    observe(PULSE+1, values[0])
    for t in TICKS[1:-1]:
        observe(t+1, torch.from_numpy(np.load(folder/f"weights/{t}.npy", allow_pickle=False)).cuda())
    step(END, tensors(snapshot(END-1)))
    V.check_base(codec, frozen)
    print("Matched first", PULSE+1, "and sampled Control forecasts, first and last Adam updates.", flush=True)


def run(out, practice, gpu, vision):
    files = R.manifest(practice, PRACTICE)
    key = "practice/optimizer/100000.npz"
    R.verified(practice, files, key)
    initial = V.optimizer(practice/"practice", END)
    for name in ("practice/weights/100000.npy", "arms/Explorer/weights/0.npy"):
        path = R.verified(practice, files, name)
        R.exact(np.load(path, allow_pickle=False), initial["weights"], name)
    folder = out/"arms"/"Control"
    old = read_json(R.verified(practice, files, "arms/Explorer/info.json"))
    settings(read_json(folder/"info.json"), old, files[key])
    with np.load(folder/"stream.npz", allow_pickle=False) as src:
        data = dict(src)
    signals = lights(END)
    if gpu:
        replay(folder, initial, data, signals, vision)
    else:
        verify(folder, practice, files, initial, data, signals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    for flag in ("out", "practice", "vision"):
        parser.add_argument("--"+flag, type=Path, required=flag != "vision")
    args = parser.parse_args()
    if args.gpu and args.vision is None:
        parser.error("--gpu requires --vision")
    run(**vars(args))
