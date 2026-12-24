"""Task 00432. Check the demonstration stream, fresh initializers and endpoint Adam steps."""
import argparse
from pathlib import Path

import numpy as np
import torch

from command_verify import C, R, V, digest, prior, read_json, replay, require
from deepgrowth_verify import PARENT, weight
from latent_wm import Predictor
import square_verify as squares

SEED = 43201
WIDTHS = {1: (192, 48, 12), 0: (96, 24, 4)}
TICKS = (0, 500, 2000, 6000, 12000, 25000, 50000, 75000, 100000)
AUDIT = (1, 99999, 100000)


def size(d):
    """Six blocks plus projections, time, position, blank token and final norm."""
    return 6*(12*d*d+13*d) + 156*d + 64


def fresh(d):
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator().manual_seed(SEED).get_state())
        net = Predictor(64, 4, 16, 8, d, 6, 4, block=2, wide=1)
    vector = torch.nn.utils.parameters_to_vector(net.parameters()).detach().numpy()
    prior.array(vector, (size(d),), np.float32, "fresh predictor")
    require(not net.out.weight.any() and not net.out.bias.any(), "Nonzero initial output")
    return net, vector


def inputs(parent):
    files = R.manifest(parent, PARENT)
    info = read_json(R.verified(parent, files, "Ordinary/info.json"))
    with np.load(R.verified(parent, files, "demos.npz"), allow_pickle=False) as demos:
        teach = C.array(demos["teach"], (100000, 4), np.uint8, "demonstrations")
    starts, legal = C.trials()
    C.check_layouts(starts)
    C.demonstration(teach, 42202, starts, legal)
    commands = V.build(teach)
    boards = squares.boards()
    signals = squares.lights(len(commands))
    require(digest(commands) == info["first"] and digest(boards) == info["book"],
            "Changed vm411 teaching observations")
    hashes = dict(first=digest(commands), lights=digest(signals), ids=digest(squares.indices(commands)))
    clips = {t: squares.render(t-1, commands, boards, signals) for t in (1, 100000)}
    return hashes, clips


def records(folder, d, device, hashes, vector):
    n = size(d)
    expected = dict(number=417, arm=f"W{d}", parameters=n, width=d, seed=SEED, device=device,
                    lr=3.e-5, vision=V.shared_vision.SHA256, parent=PARENT, ticks=list(TICKS), **hashes)
    info = read_json(folder/"info.json")
    require(all(info[key] == v for key, v in expected.items()), "Changed training settings")
    for name, suffix, times in (("weights", "npy", TICKS), ("audit", "npz", AUDIT)):
        require({p.stem for p in (folder/name).glob(f"*.{suffix}")} == set(map(str, times)),
                "Different "+name+" schedule")
    for t in TICKS:
        w = weight(folder, t, n)
        if t == 0:
            R.exact(w, vector, "initial predictor")
    rows = np.load(folder/"trace.npy", allow_pickle=False)
    prior.array(rows, (TICKS[-1], 6), np.float32, "training trace")
    require((rows[:, :2] >= 0).all() and (rows[:, 2] == n).all() and rows[0, 3] == 0
            and (rows[1:, 3] == n).all() and not rows[:, 4:].any(), "Wrong dense updates")
    return rows


def state(folder, t, vector):
    n = len(vector)
    if t == 0:
        row = dict(weights=vector, m=np.zeros_like(vector), v=np.zeros_like(vector))
    else:
        with np.load(folder/"audit"/f"{t}.npz", allow_pickle=False) as f:
            row = dict(f)
        require(set(row) == {"weights", "m", "v"}, "Wrong optimizer fields")
        for key, x in row.items():
            prior.array(x, (n,), np.float32, key)
        require((row["v"] >= 0).all(), "Negative second moment")
        if t == TICKS[-1]:
            R.exact(row["weights"], weight(folder, t, n), "final predictor")
    # Dense clocks are checked by the training process and inferred here from its trace.
    return dict(row, steps=np.full(n, t, np.int32), mask=np.full(n, t > 0, bool))


def audit(folder, d, codec, device, hashes, clips):
    net, vector = fresh(d)
    rows = records(folder, d, torch.cuda.get_device_name(device), hashes, vector)
    net.to(device).eval()
    for t in (1, TICKS[-1]):
        before, after = (state(folder, step, vector) for step in (t-1, t))
        errors = replay(before, after, folder.name, clips[t], rows[t-1], codec, net)
        if t == 1:
            # With a zero output matrix, no first-step gradient can reach earlier layers.
            internal = np.concatenate([np.full(p.numel(), not key.startswith("out."))
                                       for key, p in net.named_parameters()])
            prior.unchanged(before, after, internal, ("weights",))
            require(after["weights"][~internal].any(), "Output projection did not learn")
        print(folder.name, t, "matched both losses and reference Adam. Max errors", errors, flush=True)
    print(folder.name, "verified", len(vector), "parameters, fresh initialization,",
          len(TICKS), "snapshots and", len(rows), "dense trace rows", flush=True)


def run(out, parent, vision, card):
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda:0")
    require(("4090" if card else "3090") in torch.cuda.get_device_name(device),
            "Use the original training card")
    hashes, clips = inputs(parent)
    codec = V.shared_vision.load(device, folder=vision)
    frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    for d in WIDTHS[card]:
        audit(out/f"W{d}", d, codec, device, hashes, clips)
        V.check_base(codec, frozen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "parent", "vision"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--card", type=int, choices=(0, 1), required=True)
    run(**vars(parser.parse_args()))
