"""Task 00436. Reconstruct observed clips, pre-action forecasts and sampled Adam updates."""
import argparse
from pathlib import Path

import numpy as np
import torch

from selfplay_verify import LEFT, R, V, WIDTH, boards, lights, prior, require, window

SOURCE = "41705aaa1b4de7f6cb88be25a409200e01f606edda8f1a3ce274fe36e1c8d6f3"
LOOPS = "f8fdc14a0b08e7a8667c62b3516ca7804e788290e637be9eae6ba3c582acbb01"
START, END = 50000, 150000
SAVED = (START, 56000, 60000, 75000, 100000, 125000, 140000, END-1)
KEYS = ("before", "after", "reset", "actions")


def state(path, steps):
    with np.load(path, allow_pickle=False) as src:
        saved = dict(src)
    if "steps" in saved:
        require(saved.pop("steps").item() == steps, "Wrong optimizer step count")
    require(set(saved) == {"m", "v", "weights"}, "Unexpected Adam fields")
    for k, values in saved.items():
        prior.array(values, (WIDTH,), np.float32, k)
    require(saved["v"].min() >= 0, "Negative second moment")
    return dict(saved, mask=np.ones(WIDTH, bool), steps=np.full(WIDTH, steps, np.int32))


@torch.no_grad()
def check_prediction(codec, net, weights, clip, observed, errors):
    torch.nn.utils.vector_to_parameters(torch.from_numpy(weights).cuda(), net.parameters())
    images = torch.from_numpy(clip[None]).cuda()
    past = codec.codes(images[:, :24])
    target = images[:, 24:]
    z = past[:, -1:]+net.ahead_block(past)
    paint = codec.paint(z)
    patches = torch.stack([paint[0, :4, 4:12, x:x+8] for x in LEFT], dim=1)
    R.exact(patches.cpu().numpy(), observed, "pre-action command squares")
    pixel = (paint-target/255).square()
    actual = torch.stack(((z-codec.codes(target)).square().mean(), pixel.mean(), pixel[:, 4:].mean()))
    R.exact(actual.cpu().numpy(), errors, "forecast losses")


def replay(folder, codec, net, prefix, table, noise, initial):
    trained = folder.name in ("Fade", "Slow")
    with np.load(folder/"stream.npz", allow_pickle=False) as live:
        squares, errors = live["squares"], live["errors"]
        stream = {k: np.concatenate((prefix[k], live[k])) for k in KEYS}

    def observed(t):
        return window(t, table, stream["before"], stream["after"], stream["reset"],
                      None, stream["actions"], noise)

    def vector(t):
        return np.load(folder/"weights"/f"{t}.npy", allow_pickle=False)

    def snapshot(t):
        return state(folder/"optimizer"/f"{t}.npz", 100000+t)

    for t in (SAVED if trained else (START, START+5999)):
        if trained and t == END-1:
            w = snapshot(t)["weights"]
        elif trained:
            w = vector(t)
        else:
            w = vector(START)
        check_prediction(codec, net, w, observed(t+1), squares[t-START], errors[t-START])
    if trained:
        for t in (56000, 100000, END):
            R.exact(snapshot(t)["weights"], vector(t), "optimizer and saved test weights")
        for t in (START+1, END):
            old = initial if t == START+1 else snapshot(t-1)
            new = snapshot(t)
            batch = torch.from_numpy(observed(t)[None]).cuda()
            losses, grad = prior.gradient(codec, net, torch.from_numpy(old["weights"]).cuda(), batch)
            R.exact(losses, errors[t-START-1, :2], "independently computed training losses")
            delta = R.adam(old, new, grad, 3.e-6)
            print(folder.name, t, "matched Adam. Maximum errors", delta, flush=True)
    print(folder.name, "verified sampled command predictions, boards and losses", flush=True)


def run(out, parent, loops, vision):
    torch.use_deterministic_algorithms(True)
    require("4090" in torch.cuda.get_device_name(), "Use the original training card")
    manifest = R.manifest(parent, SOURCE)
    R.manifest(loops, LOOPS)
    with np.load(R.verified(parent, manifest, "Lit/Live/stream.npz"), allow_pickle=False) as data:
        prefix = {k: data[k][:START].copy() for k in KEYS}
    initial = state(R.verified(parent, manifest, "Lit/Live/audit/50000.npz"), 150000)
    table = boards().reshape(36, 36, 64, 64)
    noise = lights(END)
    codec, net = V.initial(vision, "cuda")
    net.requires_grad_(True)
    frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    for name in ("Stuck", "Rescue", "Slow", "Fade"):
        replay(out/"arms"/name, codec, net, prefix, table, noise, initial)
    V.check_base(codec, frozen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "loops", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    run(**vars(parser.parse_args()))
