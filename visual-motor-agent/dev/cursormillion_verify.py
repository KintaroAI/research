"""Task 00433. Verify six continuous training histories and replay three steps per width."""
import argparse
from pathlib import Path

import numpy as np
import torch

from command_verify import C, R, V, digest, prior, read_json, replay, require
from cursorwidth_verify import PARENT, SEED, WIDTHS, fresh, size, squares, weight

SOURCE = "d40576e07cc5f8edab16eda5d69ea2d62561f0cd2986ae89dacf5dd9b0af3a92"
TICKS = (100000, 125000, 150000, 200000, 250000, 300000, 400000, 500000, 600000,
         750000, 900000, 1000000, 1100000)
START, END, CHUNK = TICKS[0], TICKS[-1], 25000
AUDIT = (100001, 125000, 125001, 500000, 1000000, 1099999, 1100000)
REPLAY = (100001, 125001, 1100000)


def demonstrations(count):
    """Walk two shortest paths per episode, drawing a new target even on the second click."""
    starts, legal = C.trials()
    C.check_layouts(starts)
    rng = np.random.default_rng(42202)
    pairs = legal.tolist()
    choices = [[b for a, b in pairs if a == cell] for cell in range(36)]
    rows = np.empty((count, 4), np.uint8)
    i = 0
    while i < count:
        cursor, goal = pairs[rng.integers(len(pairs))]
        beginning = i
        for _ in range(2):
            while cursor != goal:
                rows[i] = cursor, goal, goal, i == beginning
                dx = goal % 6 - cursor % 6
                cursor += (1 if dx > 0 else -1) if dx else (6 if goal > cursor else -6)
                i += 1
                if i == count:
                    break
            if i == count:
                break
            pool = choices[cursor]
            goal = pool[rng.integers(len(pool))]
            rows[i] = cursor, cursor, goal, False
            i += 1
            if i == count:
                break
    C.demonstration(rows, 42202, starts, legal)
    return rows


def inputs(parent):
    """Reconstruct global clip IDs and command pixels without the trainer's chunk mapping."""
    files = R.manifest(parent, PARENT)
    info = read_json(R.verified(parent, files, "Ordinary/info.json"))
    rows = demonstrations(END)
    with np.load(R.verified(parent, files, "demos.npz"), allow_pickle=False) as f:
        R.exact(rows[:START], f["teach"], "vm411 demonstration prefix")
    commands = V.build(rows)
    ids = squares.indices(commands)
    signals = squares.lights(END)
    boards = squares.boards()
    streams = dict(first=commands, ids=ids, lights=signals)
    prefix = {k: digest(v[:START]) for k, v in streams.items()}
    require(info["first"] == prefix["first"] and info["book"] == digest(boards)
            and info["light_seed"] == squares.SEED, "Wrong vm411 cursor history")
    hashes = dict(demos=digest(rows), **{k: digest(v) for k, v in streams.items()})
    clips = {t: squares.render(t-1, commands, boards, signals) for t in REPLAY}
    return prefix, hashes, clips


def optimizer(folder, t, n):
    with np.load(folder/"audit"/f"{t}.npz", allow_pickle=False) as saved:
        row = dict(saved)
    require(set(row) == {"weights", "m", "v"}, "Unexpected Adam fields")
    for k, value in row.items():
        prior.array(value, (n,), np.float32, k)
    require((row["v"] >= 0).all(), "Negative Adam second moment")
    if t in TICKS:
        R.exact(row["weights"], weight(folder, t, n), f"predictor and Adam at {t}")
    # Dense clocks are checked in the trainer at every save. Only moments are archived.
    return dict(row, steps=np.full(n, t, np.int32), mask=np.ones(n, bool))


def inherited(widths, files, arm, common, prefix):
    for name in ("info.json", f"state_{START}.json", f"weights/{START}.npy", f"audit/{START}.npz"):
        R.verified(widths, files, f"{arm}/{name}")
    folder = widths/arm
    expected = dict(number=417, **common, **prefix)
    old = read_json(folder/"info.json")
    require(all(old[k] == v for k, v in expected.items()), "Different vm417 prefix or settings")
    return optimizer(folder, START, common["parameters"])


def records(folder, common, hashes, original):
    info = read_json(folder/"info.json")
    expected = dict(number=418, widths=SOURCE, start=START, chunk=CHUNK, ticks=list(TICKS),
                    **common, **hashes)
    require(all(info[k] == v for k, v in expected.items()), "Changed training settings or stream")
    n = common["parameters"]
    for sub, pattern, names in (("audit", "*.npz", {f"{t}.npz" for t in AUDIT}),
                                ("weights", "*.npy", {f"{t}.npy" for t in TICKS}),
                                ("", "state_*.json", {f"state_{t}.json" for t in TICKS})):
        require({p.name for p in (folder/sub).glob(pattern)} == names, "Different save schedule")
    for t in TICKS:
        w = weight(folder, t, n)
        if t == START:
            R.exact(w, original["weights"], "resumed predictor")
    rows = np.load(folder/"trace.npy", allow_pickle=False)
    prior.array(rows, (END-START, 6), np.float32, "trace")
    require((rows[:, :2] >= 0).all() and (rows[:, 2:4] == n).all() and not rows[:, 4:].any(),
            "Missing dense update or overlap")
    return rows


def audit(folder, widths, files, d, device, codec, prefix, hashes, clips):
    n = size(d)
    common = dict(arm=f"W{d}", parameters=n, width=d, seed=SEED, lr=3.e-5, parent=PARENT,
                  device=torch.cuda.get_device_name(device), vision=V.shared_vision.SHA256)
    before = inherited(widths, files, folder.name, common, prefix)
    rows = records(folder, common, hashes, before)
    net = fresh(d)[0].to(device).eval()
    previous = START
    for t in AUDIT:
        after = optimizer(folder, t, n)
        if t in REPLAY:
            require(previous == t-1, "Missing pre-update optimizer")
            errors = replay(before, after, folder.name, clips[t], rows[t-START-1], codec, net)
            print(folder.name, t, "matched losses and reference Adam. Max errors", errors, flush=True)
        previous, before = t, after
    print(folder.name, "verified vm417 resume,", len(rows), "dense trace rows,", len(TICKS),
          "weights and", len(AUDIT), "optimizer snapshots", flush=True)


def run(out, vision, parent, widths, card):
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda:0")
    require(("3090", "4090")[card] in torch.cuda.get_device_name(device), "Wrong training card")
    files = R.manifest(widths, SOURCE)
    data = inputs(parent)
    print("Checked", END, "demonstrations, held-out exclusion, initial prefix and command history",
          flush=True)
    codec = V.shared_vision.load(device, folder=vision)
    frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    for d in WIDTHS[card]:
        audit(out/f"W{d}", widths, files, d, device, codec, *data)
        V.check_base(codec, frozen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "parent", "widths"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--card", type=int, choices=(0, 1), required=True)
    run(**vars(parser.parse_args()))
